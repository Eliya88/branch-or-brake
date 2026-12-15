"""P2 log-once generation (spec path P-Gen, P2): vanilla CoT samples in vLLM, sharded.

One registry entry, `shards` Slurm array tasks. Shard k takes problems k, k+n, k+2n, ...
of the entry's problem list (loader order, so every level is spread over all shards) and
writes its own run directory:

    <BOB_RUNS_DIR>/<run_id>/<tag>/shard-<k>/   manifest.json, generations.jsonl,
                                              samples.jsonl, summary.json

Every record keeps the generated `token_ids` and the `prompt_ids`, which annotation needs.
Resume is the same command again: finished samples are skipped. vLLM returns outputs only
at the end of a `generate` call, so requests go in chunks (`--chunk-size`) and at most one
chunk is lost when a job is killed.

    slurm/submit.sh --array=0-7 -- python -m bob.orchestration.generate --run-id p2-math500-gen
    python -m bob.orchestration.generate --run-id p2-math500-gen --merge

`--merge` writes `<tag>/summary.json` over all shards and reports missing samples.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bob.data.loaders import Problem
from bob.orchestration import runinfo
from bob.orchestration.registry import RunConfig, load_registry_entry
from bob.orchestration.smoke import SAMPLES, SUMMARY, build_requests, record_key, summarize

DEFAULT_TAG = "main"


def shard_problems(problems: Sequence[Problem], shard: int, n_shards: int) -> list[Problem]:
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} out of range for {n_shards} shards")
    return list(problems[shard::n_shards])


def shard_index(arg: int | None) -> int:
    if arg is not None:
        return arg
    env = os.environ.get("SLURM_ARRAY_TASK_ID")
    if env is None:
        raise SystemExit("give --shard or run as a Slurm array task")
    return int(env)


def run_root(cfg: RunConfig, tag: str) -> Path:
    return runinfo.runs_root() / cfg.run_id / tag


def shard_dir(cfg: RunConfig, tag: str, shard: int) -> Path:
    return run_root(cfg, tag) / f"shard-{shard:03d}"


def load_problems(cfg: RunConfig) -> list[Problem]:
    from bob.data.loaders import load, select

    return select(
        load(cfg.dataset.name), cfg.dataset.limit, cfg.dataset.levels, cfg.dataset.subset_seed
    )


def merge(cfg: RunConfig, tag: str, problems: Sequence[Problem]) -> dict[str, Any]:
    """Summary over all shards. Raises if a shard has a sample from another shard."""
    root = run_root(cfg, tag)
    samples: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    per_shard = {}
    for k in range(cfg.shards):
        d = shard_dir(cfg, tag, k)
        own = {p.problem_id for p in shard_problems(problems, k, cfg.shards)}
        rows = list(runinfo.read_jsonl(d / SAMPLES))
        bad = [r["problem_id"] for r in rows if r["problem_id"] not in own]
        if bad:
            raise ValueError(f"shard {k} holds problems of another shard: {bad[:3]}")
        samples.extend(rows)
        manifest = d / "manifest.json"
        if manifest.exists():
            sessions.extend(json.loads(manifest.read_text(encoding="utf-8"))["sessions"])
        per_shard[k] = len(rows)
    expected = {
        r.key
        for r in build_requests(cfg, problems, lambda p: ())  # keys only, no tokenizer
    }
    have = {record_key(s) for s in samples}
    summary = summarize(samples, sessions, n_expected=len(expected))
    summary["run_id"] = cfg.run_id
    summary["per_shard"] = per_shard
    summary["n_missing"] = len(expected - have)
    summary["n_duplicate"] = len(samples) - len(have)
    runinfo.write_json(root / SUMMARY, summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG, help="run directory name under the run id")
    ap.add_argument("--shard", type=int, help="shard index (default: SLURM_ARRAY_TASK_ID)")
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="requests per vLLM call. Smaller loses less on a kill and lets --stop-after-s "
        "act sooner, larger batches better as short traces finish",
    )
    ap.add_argument("--stop-after-s", type=float, help="start no new chunk after this long")
    ap.add_argument("--grader-workers", type=int, default=4)
    ap.add_argument("--merge", action="store_true", help="summarize all shards and exit")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_registry_entry(args.run_id)
    if cfg.backend != "vllm":
        raise SystemExit(f"{cfg.run_id} is a {cfg.backend} entry, P-Gen needs vllm")
    problems = load_problems(cfg)
    if args.merge:
        s = merge(cfg, args.tag, problems)
        keys = ("n_expected", "n_done", "n_missing", "n_duplicate", "accuracy", "mean_tokens")
        print({k: s.get(k) for k in keys}, flush=True)
        print("truncation_rate:", s.get("truncation_rate"), "throughput:", s.get("throughput"))
        return

    from transformers import AutoTokenizer

    from bob.data.prompts import prompt_token_ids
    from bob.orchestration.smoke import run
    from bob.orchestration.smoke_vllm import VLLMBackend

    k = shard_index(args.shard)
    mine = shard_problems(problems, k, cfg.shards)
    out = shard_dir(cfg, args.tag, k)
    out.mkdir(parents=True, exist_ok=True)
    print(f"shard {k}/{cfg.shards}: {len(mine)} problems -> {out}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.id, revision=cfg.model.revision)
    summary = run(
        cfg,
        VLLMBackend(cfg, tokenizer, chunk_size=args.chunk_size),
        mine,
        lambda p: prompt_token_ids(tokenizer, cfg.prompt_template_id, p.question),
        run_dir=out,
        stop_after_s=args.stop_after_s,
        grader_workers=args.grader_workers,
        shard={"index": k, "count": cfg.shards},
    )
    keys = ("n_expected", "n_done", "accuracy", "mean_tokens", "truncation_rate")
    print({key: summary.get(key) for key in keys}, flush=True)
    print("throughput:", summary.get("throughput"), flush=True)


if __name__ == "__main__":
    main()
