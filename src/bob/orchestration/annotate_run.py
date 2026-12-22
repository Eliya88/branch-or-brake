"""P2 annotation of logged traces (spec path P-Annot, P2), sharded and resumable.

Reads the generations of a P-Gen run (all its shards), keeps samples with
`sample_idx < --samples-per-problem`, and annotates them in HF:

    <BOB_RUNS_DIR>/<gen run_id>/<tag>/annot/shard-<k>/
        <trace>.json   meta + per-checkpoint records (probes, EAT, drift, entropy)
        <trace>.npz    per-token entropy, confidence, log-probability, segment sums
        timing.jsonl   one line per annotated trace

A trace goes to annotation shard crc32(trace name) mod n, so its shard never changes.
A trace counts as done when its .json exists. The .npz is written first and the .json last, both atomically,
so a killed job never leaves a half-written trace that looks finished.

    slurm/submit.sh --array=0-3 -- python -m bob.orchestration.annotate_run \\
        --gen-run-id p2-math500-gen --samples-per-problem 4 --shards 4

`--limit N` annotates only the first N traces of the shard (G1 timing runs). Rerunning a
shard folder with different settings is refused, so a folder never mixes trace formats.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root, shard_index
from bob.orchestration.registry import load_registry_entry
from bob.orchestration.smoke import GENERATIONS


def trace_name(rec: dict[str, Any]) -> str:
    pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", rec["problem_id"]).strip("_")
    return f"{pid}__s{rec['seed']}_k{rec['sample_idx']}"


def iter_generations(root: Path) -> Iterator[dict[str, Any]]:
    for shard in sorted(root.glob("shard-*")):
        yield from runinfo.read_jsonl(shard / GENERATIONS)


def select_traces(records: Sequence[dict[str, Any]], samples_per_problem: int | None):
    keep = [
        r for r in records if samples_per_problem is None or r["sample_idx"] < samples_per_problem
    ]
    keep.sort(key=lambda r: (r["problem_id"], r["seed"], r["sample_idx"]))
    names = [trace_name(r) for r in keep]
    if len(set(names)) != len(names):
        raise ValueError("two traces map to the same file name")
    return keep


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_trace(out: Path, name: str, ann) -> None:
    _atomic_npz(out / f"{name}.npz", ann.arrays)
    tmp = out / f"{name}.json.tmp"
    tmp.write_text(
        json.dumps(
            _sanitize({"meta": ann.meta, "checkpoints": ann.checkpoints}),
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, out / f"{name}.json")


# Answer-probe wordings an annotation may log (bob.signals.probe.TEMPLATES minus "forced",
# which only runs at the end of an unfinished trace). Kept here so this module imports
# without torch. tests/test_engine.py checks the two lists agree.
PROBE_TEMPLATES = ("deer", "dynasor")
# Spec P2 (D rows 3-4): annotate 4 of 8 MATH-500 samples and 8 of 16 AIME samples.
# The pilot (and anything else) annotates every sample.
ANNOT_SAMPLES = {"math500": 4, "aime": 8}


def annotation_shard(name: str, n_shards: int) -> int:
    """Stable shard of a trace: depends only on its name, never on which other traces
    exist, so annotating before P-Gen finishes cannot move a trace to another shard."""
    return zlib.crc32(name.encode("utf-8")) % n_shards


def parse_templates(text: str | None, dataset: str) -> tuple[str, ...]:
    if text is None:  # spec P2: both wordings on the pilot only
        return ("deer", "dynasor") if dataset == "pilot" else ("deer",)
    names = tuple(t.strip() for t in text.split(",") if t.strip())
    bad = [t for t in names if t not in PROBE_TEMPLATES]
    if not names or bad or len(set(names)) != len(names):
        raise SystemExit(f"bad --templates {text!r}, choose from deer, dynasor")
    return names


def resolve_samples_per_problem(value: int | None, dataset: str) -> int | None:
    """None picks the spec default for the dataset, None after that means all samples."""
    if value is None:
        return ANNOT_SAMPLES.get(dataset)
    if value < 1:
        raise SystemExit("--samples-per-problem must be at least 1")
    return value


def _sanitize(obj):
    """NaN and inf become None, numpy scalars become Python numbers (strict JSON)."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen-run-id", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument(
        "--samples-per-problem",
        type=int,
        help="annotate samples 0..N-1 of each problem (default: 4 on math500, 8 on aime, else all)",
    )
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, help="default: SLURM_ARRAY_TASK_ID, or 0 if unset")
    ap.add_argument(
        "--templates",
        help="comma-separated probe templates (default: deer,dynasor on the pilot, else deer)",
    )
    ap.add_argument("--no-eat", action="store_true")
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--cached-token-cap", type=int, default=100_000)
    ap.add_argument("--limit", type=int, help="annotate at most this many traces")
    ap.add_argument("--min-tokens", type=int, default=0, help="skip shorter traces")
    ap.add_argument("--stop-after-s", type=float, help="start no new trace after this long")
    ap.add_argument("--out-name", default="annot", help="output folder under the run tag")
    return ap.parse_args(argv)


def annotation_settings(args, templates) -> dict:
    """Everything that changes the content of a trace file. A shard folder holds one."""
    return {
        "templates": list(templates),
        "eat": not args.no_eat,
        "grid": args.grid,
        "samples_per_problem": args.samples_per_problem,
        "shards": args.shards,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.time()
    cfg = load_registry_entry(args.gen_run_id)
    templates = parse_templates(args.templates, cfg.dataset.name)
    args.samples_per_problem = resolve_samples_per_problem(
        args.samples_per_problem, cfg.dataset.name
    )
    if args.shards < 1:
        raise SystemExit("--shards must be at least 1")
    shard = args.shard
    if shard is None:
        shard = shard_index(None) if "SLURM_ARRAY_TASK_ID" in os.environ else 0
    if not 0 <= shard < args.shards:
        raise SystemExit(f"shard {shard} out of range for {args.shards} shards")

    root = run_root(cfg, args.tag)
    traces = select_traces(list(iter_generations(root)), args.samples_per_problem)
    empty = [trace_name(t) for t in traces if t["gen_tokens"] == 0]
    traces = [t for t in traces if t["gen_tokens"] >= max(args.min_tokens, 1)]
    mine = [t for t in traces if annotation_shard(trace_name(t), args.shards) == shard]
    out = root / args.out_name / f"shard-{shard:03d}"
    out.mkdir(parents=True, exist_ok=True)

    settings = annotation_settings(args, templates)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["settings"] != settings:
            raise SystemExit(
                f"{out} was annotated with {manifest['settings']}, not {settings}. "
                "Use another --out-name."
            )
    else:
        manifest = {
            "gen_run_id": cfg.run_id,
            "tag": args.tag,
            "model": {"id": cfg.model.id, "revision": cfg.model.revision, "dtype": cfg.model.dtype},
            "dataset": cfg.dataset.name,
            "shard": {"index": shard, "count": args.shards},
            "settings": settings,
            "sessions": [],
            "status": "running",
        }

    todo = [t for t in mine if not (out / f"{trace_name(t)}.json").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(traces)} traces, shard {shard}/{args.shards}: {len(todo)} to do -> {out}")
    if empty:
        print(f"skipping {len(empty)} empty traces: {empty[:5]}")
    session = {
        "started_unix": started,
        "args": vars(args),
        "git": runinfo.git_info(),
        "libraries": runinfo.library_versions(),
        "gpus": runinfo.gpu_info(),
        "slurm": runinfo.slurm_info(),
        "n_shard_traces": len(mine),
        "n_todo": len(todo),
        "skipped_empty": empty,
    }
    manifest["sessions"].append(session)
    runinfo.write_json(manifest_path, manifest)
    done = 0
    if todo:
        done = _annotate(args, cfg, templates, todo, out, started)
    session["n_done"] = done
    session["ended_unix"] = time.time()
    n_have = sum((out / f"{trace_name(t)}.json").exists() for t in mine)
    manifest["n_annotated"] = n_have
    manifest["status"] = "complete" if n_have == len(mine) else "partial"
    runinfo.write_json(manifest_path, manifest)


def _annotate(args, cfg, templates, todo, out: Path, started: float) -> int:
    import torch
    from transformers import AutoTokenizer

    from bob.data.prompts import stop_token_ids
    from bob.runtime.hf import Runtime
    from bob.signals.annotate import CANDIDATE_LAYERS, Annotator, AnnotatorConfig

    tok = AutoTokenizer.from_pretrained(cfg.model.id, revision=cfg.model.revision)
    if tok.eos_token_id is None:
        raise SystemExit("tokenizer has no EOS id")
    rt = Runtime.from_pretrained(
        cfg.model.id,
        cfg.model.revision,
        dtype=cfg.model.dtype,
        attn_impl=cfg.model.attn_impl,
        capture_layers=CANDIDATE_LAYERS,
        vocab_limit=len(tok),
        pad_id=tok.pad_token_id or 0,
    )
    acfg = AnnotatorConfig(
        templates=templates,
        eat=not args.no_eat,
        grid=args.grid,
        cached_token_cap=args.cached_token_cap,
    )
    annotator = Annotator(rt, tok, stop_token_ids(tok), acfg)
    done = 0
    for i, rec in enumerate(todo):
        if args.stop_after_s is not None and time.time() - started > args.stop_after_s:
            print(f"stopping after {i} traces (time limit)", flush=True)
            break
        torch.cuda.reset_peak_memory_stats()
        meta = {k: rec[k] for k in ("problem_id", "seed", "sample_idx", "sample_seed")}
        meta["finish_reason"] = rec["finish_reason"]
        ann = annotator.annotate(rec["prompt_ids"], rec["token_ids"], meta)
        ann.meta["peak_alloc_bytes"] = torch.cuda.max_memory_allocated()
        name = trace_name(rec)
        write_trace(out, name, ann)
        done += 1
        t = ann.meta["timing"]
        runinfo.append_jsonl(
            out / "timing.jsonl",
            {
                "trace": name,
                "gen_tokens": rec["gen_tokens"],
                "n_positions": ann.meta["n_positions"],
                "n_detector_checkpoints": ann.meta["n_detector_checkpoints"],
                "peak_alloc_bytes": ann.meta["peak_alloc_bytes"],
                **t,
            },
        )
        print(
            f"[{i + 1}/{len(todo)}] {name} {rec['gen_tokens']} tok, "
            f"{ann.meta['n_positions']} pos, {t['total_s']:.1f}s",
            flush=True,
        )
    return done


if __name__ == "__main__":
    main()
