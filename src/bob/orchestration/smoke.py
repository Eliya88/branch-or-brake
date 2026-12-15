"""P0 smoke and calibration run (spec D row 1 and "P0 Setup").

Runs one registry entry end to end: select problems, build prompt token ids, generate
with a backend, grade, and write a run directory:

    <BOB_RUNS_DIR>/<run_id>/<UTC time>-j<job>/
        manifest.json       config and its hash, problem-list hash, git commit, library
                            versions, GPU, Slurm ids, one entry per session, status
        generations.jsonl   one line per finished sample, appended as samples finish
        samples.jsonl       generations plus grading, rewritten at the end of a session
        summary.json        accuracy, trace lengths, truncation rate, throughput, memory

The backends are `smoke_vllm.py` (batched generation) and `smoke_hf.py` (plain decode,
one sequence at a time). Both receive the same prompt token ids. A session killed by
Slurm keeps every finished sample, and `--resume <run dir>` continues it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from bob.data.loaders import Problem, problem_list_hash
from bob.orchestration import runinfo
from bob.orchestration.registry import RunConfig, config_hash, load_registry_entry
from bob.orchestration.seeding import derive_seed

GENERATIONS = "generations.jsonl"
SAMPLES = "samples.jsonl"
SUMMARY = "summary.json"
MANIFEST = "manifest.json"
TOKEN_KEYS = ("prompt_ids", "token_ids")


@dataclass(frozen=True)
class Request:
    """One sequence to generate."""

    problem: Problem
    seed: int
    sample_idx: int
    sample_seed: int
    prompt_ids: tuple[int, ...]

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.problem.problem_id, self.seed, self.sample_idx)


def generation_record(
    req: Request,
    *,
    gen_tokens: int,
    finish_reason: str,
    text: str,
    gen_s: float | None = None,
    peak_alloc_bytes: int | None = None,
    token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """The line a backend emits for one finished sequence.

    `token_ids` (the generated ids) are kept when given, so the trace can be annotated
    later without re-tokenizing its text.
    """
    rec = {
        "problem_id": req.problem.problem_id,
        "seed": req.seed,
        "sample_idx": req.sample_idx,
        "sample_seed": req.sample_seed,
        "level": req.problem.level,
        "subject": req.problem.subject,
        "gold": req.problem.gold,
        "prompt_tokens": len(req.prompt_ids),
        "gen_tokens": gen_tokens,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "gen_s": gen_s,
        "peak_alloc_bytes": peak_alloc_bytes,
        "text": text,
    }
    if token_ids is not None:
        rec["prompt_ids"] = list(req.prompt_ids)
        rec["token_ids"] = list(token_ids)
    return rec


def record_key(rec: dict[str, Any]) -> tuple[str, int, int]:
    return (rec["problem_id"], rec["seed"], rec["sample_idx"])


class Backend(Protocol):
    name: str

    def load(self, requests: Sequence[Request]) -> dict[str, Any]:
        """Load the model. Returns facts for the manifest (load time and so on)."""
        ...

    def generate(
        self,
        requests: Sequence[Request],
        emit: Callable[[dict[str, Any]], None],
        should_stop: Callable[[], bool],
    ) -> dict[str, Any]:
        """Generate every request, calling `emit(generation_record(...))` as each finishes.

        Returns facts for the manifest, including `gen_wall_s`, the wall time spent
        generating.
        """
        ...


def build_requests(
    cfg: RunConfig,
    problems: Sequence[Problem],
    prompt_ids: Callable[[Problem], Sequence[int]],
) -> list[Request]:
    """Seed-major order: every problem for seed 0, then every problem for seed 1, ..."""
    cache = {p.problem_id: tuple(prompt_ids(p)) for p in problems}
    return [
        Request(
            problem=p,
            seed=seed,
            sample_idx=k,
            sample_seed=derive_seed(seed, p.problem_id, k),
            prompt_ids=cache[p.problem_id],
        )
        for seed in cfg.sampling.seeds
        for p in problems
        for k in range(cfg.sampling.n_samples)
    ]


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _length_stats(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tokens = [s["gen_tokens"] for s in samples]
    return {
        "n": len(samples),
        "accuracy": sum(s["correct"] for s in samples) / len(samples),
        "mean_tokens": statistics.fmean(tokens),
        "median_tokens": statistics.median(tokens),
        "p90_tokens": _quantile(tokens, 0.9),
        "max_tokens": max(tokens),
        "truncation_rate": sum(s["truncated"] for s in samples) / len(samples),
    }


def summarize(
    samples: Sequence[dict[str, Any]], sessions: Sequence[dict[str, Any]], n_expected: int
) -> dict[str, Any]:
    """Run-level numbers for spec section F and the cached-token cap (B.2)."""
    out: dict[str, Any] = {"n_expected": n_expected, "n_done": len(samples)}
    if not samples:
        return out
    out.update(_length_stats(samples))
    out["grade_status"] = dict(Counter(s["grade_status"] for s in samples))
    levels = sorted({s["level"] for s in samples if s["level"] is not None})
    out["by_level"] = {
        str(lv): _length_stats([s for s in samples if s["level"] == lv]) for lv in levels
    }

    total_tokens = sum(s["gen_tokens"] for s in samples)
    wall = sum(sess.get("gen_wall_s") or 0.0 for sess in sessions)
    throughput: dict[str, Any] = {
        "total_gen_tokens": total_tokens,
        "gen_wall_s": wall,
        # Tokens over generation wall time. For vLLM this is the batched rate. For HF
        # plain decode it is the single-stream rate including prefill.
        "tok_per_s": total_tokens / wall if wall > 0 else None,
    }
    timed = [s for s in samples if s.get("gen_s")]
    if timed:
        throughput["per_sample_tok_per_s_median"] = statistics.median(
            s["gen_tokens"] / s["gen_s"] for s in timed
        )
    out["throughput"] = throughput

    memory: dict[str, Any] = {
        "gpu_used_peak_mib": max(
            (sess["gpu_used_peak_mib"] for sess in sessions if sess.get("gpu_used_peak_mib")),
            default=None,
        )
    }
    peaks = [s for s in samples if s.get("peak_alloc_bytes")]
    if peaks:
        top = max(peaks, key=lambda s: s["peak_alloc_bytes"])
        memory["torch_peak_alloc_bytes"] = top["peak_alloc_bytes"]
        memory["torch_peak_alloc_seq_tokens"] = top["prompt_tokens"] + top["gen_tokens"]
    out["memory"] = memory
    return out


def grade_records(records: Sequence[dict[str, Any]], workers: int = 4) -> list[dict[str, Any]]:
    from bob.grading.grader import Grader

    with Grader(workers=workers) as grader:
        results = grader.grade_many((r["text"], r["gold"]) for r in records)
    return [
        {**r, "extracted": g.extracted, "correct": g.correct, "grade_status": g.status}
        for r, g in zip(records, results, strict=True)
    ]


def run(
    cfg: RunConfig,
    backend: Backend,
    problems: Sequence[Problem],
    prompt_ids: Callable[[Problem], Sequence[int]],
    *,
    run_dir: Path,
    overrides: dict[str, Any] | None = None,
    stop_after_s: float | None = None,
    grader_workers: int = 4,
    shard: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate whatever is missing in `run_dir`, then grade and summarize everything.

    `run_dir` may be new (empty) or a previous session's directory. Returns the summary.
    """
    started = time.time()
    gen_path = run_dir / GENERATIONS
    manifest_path = run_dir / MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_hash"] != config_hash(cfg):
            raise ValueError(f"{run_dir} was started with a different config")
    else:
        manifest = {
            "run_id": cfg.run_id,
            "backend": backend.name,
            "config": dataclasses.asdict(cfg),
            "config_hash": config_hash(cfg),
            "overrides": overrides or {},
            "problem_list_hash": problem_list_hash(problems),
            "n_problems": len(problems),
            "shard": shard,
            "sessions": [],
            "status": "running",
        }

    requests = build_requests(cfg, problems, prompt_ids)
    done = {record_key(r) for r in runinfo.read_jsonl(gen_path)}
    todo = [r for r in requests if r.key not in done]

    session: dict[str, Any] = {
        "started_unix": started,
        "git": runinfo.git_info(),
        "libraries": runinfo.library_versions(),
        "gpus": runinfo.gpu_info(),
        "slurm": runinfo.slurm_info(),
        "n_todo": len(todo),
    }
    manifest["sessions"].append(session)
    manifest["status"] = "running"
    runinfo.write_json(manifest_path, manifest)

    if todo:
        deadline = None if stop_after_s is None else started + stop_after_s
        with runinfo.GpuMemorySampler() as sampler:
            session["load"] = backend.load(todo)
            stats = backend.generate(
                todo,
                emit=lambda rec: runinfo.append_jsonl(gen_path, rec),
                should_stop=lambda: deadline is not None and time.time() > deadline,
            )
        session.update(stats)
        session["gpu_used_peak_mib"] = sampler.peak_mib
    session["ended_unix"] = time.time()

    # Token ids stay in generations.jsonl only. samples.jsonl is graded metadata and
    # text, written to a temporary file first so a killed job never leaves half of it.
    records = [
        {k: v for k, v in r.items() if k not in TOKEN_KEYS} for r in runinfo.read_jsonl(gen_path)
    ]
    samples = grade_records(records, workers=grader_workers)
    tmp = run_dir / (SAMPLES + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    os.replace(tmp, run_dir / SAMPLES)
    summary = summarize(samples, manifest["sessions"], n_expected=len(requests))
    summary["run_id"] = cfg.run_id
    summary["backend"] = backend.name
    summary["overrides"] = manifest["overrides"]
    runinfo.write_json(run_dir / SUMMARY, summary)

    manifest["status"] = "complete" if len(samples) == len(requests) else "partial"
    runinfo.write_json(manifest_path, manifest)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True, help="registry entry in configs/registry/")
    ap.add_argument("--resume", type=Path, help="continue an earlier session's run directory")
    ap.add_argument(
        "--stop-after-s",
        type=float,
        help="start no new sample after this many seconds (keep it below the Slurm limit)",
    )
    ap.add_argument("--grader-workers", type=int, default=4)
    debug = ap.add_argument_group("debug overrides (recorded in the manifest, run dir ends -debug)")
    debug.add_argument("--limit", type=int, help="number of problems instead of the entry's")
    debug.add_argument("--max-new-tokens", type=int, help="token cap instead of the entry's")
    return ap.parse_args(argv)


def apply_overrides(cfg: RunConfig, args: argparse.Namespace) -> tuple[RunConfig, dict[str, Any]]:
    overrides: dict[str, Any] = {}
    if args.limit is not None:
        cfg = dataclasses.replace(cfg, dataset=dataclasses.replace(cfg.dataset, limit=args.limit))
        overrides["dataset.limit"] = args.limit
    if args.max_new_tokens is not None:
        cfg = dataclasses.replace(
            cfg,
            sampling=dataclasses.replace(cfg.sampling, max_new_tokens=args.max_new_tokens),
        )
        overrides["sampling.max_new_tokens"] = args.max_new_tokens
    if overrides:
        overrides["original_config_hash"] = config_hash(load_registry_entry(cfg.run_id))
    return cfg, overrides


def main(backend_name: str, make_backend: Callable[[RunConfig, Any], Backend], argv=None) -> None:
    """Shared entry point of `smoke_vllm` and `smoke_hf`."""
    from transformers import AutoTokenizer

    from bob.data.loaders import load, select
    from bob.data.prompts import prompt_token_ids

    args = parse_args(argv)
    cfg = load_registry_entry(args.run_id)
    if cfg.backend != backend_name:
        raise SystemExit(f"{cfg.run_id} is a {cfg.backend} entry, not {backend_name}")
    cfg, overrides = apply_overrides(cfg, args)

    problems = select(
        load(cfg.dataset.name), cfg.dataset.limit, cfg.dataset.levels, cfg.dataset.subset_seed
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.id, revision=cfg.model.revision)
    run_dir = args.resume or runinfo.new_run_dir(
        runinfo.runs_root(), cfg.run_id, debug=bool(overrides)
    )
    print(f"run dir: {run_dir}", flush=True)
    summary = run(
        cfg,
        make_backend(cfg, tokenizer),
        problems,
        lambda p: prompt_token_ids(tokenizer, cfg.prompt_template_id, p.question),
        run_dir=run_dir,
        overrides=overrides,
        stop_after_s=args.stop_after_s,
        grader_workers=args.grader_workers,
    )
    keys = ("n_expected", "n_done", "accuracy", "mean_tokens", "truncation_rate")
    print({k: summary.get(k) for k in keys}, flush=True)
    print("throughput:", summary.get("throughput"), flush=True)
    print("memory:", summary.get("memory"), flush=True)
