"""P2 annotation of logged traces (spec path P-Annot, P2), sharded and resumable.

Reads the generations of a P-Gen run (all its shards), keeps samples with
`sample_idx < --samples-per-problem`, and annotates them in HF:

    <BOB_RUNS_DIR>/<gen run_id>/<tag>/annot/shard-<k>/
        <trace>.json   meta + per-checkpoint records (probes, EAT, drift, entropy)
        <trace>.npz    per-token entropy, confidence, log-probability, segment sums
        timing.jsonl   one line per annotated trace

Trace k of the sorted trace list goes to annotation shard k mod n. A trace counts as done
when its .json exists. The .npz is written first and the .json last, both atomically,
so a killed job never leaves a half-written trace that looks finished.

    slurm/submit.sh --array=0-3 -- python -m bob.orchestration.annotate_run \\
        --gen-run-id p2-math500-gen --samples-per-problem 4 --shards 4

`--limit N` annotates only the first N traces of the shard (G1 timing runs).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root, shard_index
from bob.orchestration.registry import load_registry_entry
from bob.orchestration.smoke import GENERATIONS

EOS_ID = 151643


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


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def write_trace(out: Path, name: str, ann) -> None:
    _atomic_npz(out / f"{name}.npz", ann.arrays)
    tmp = out / f"{name}.json.tmp"
    tmp.write_text(
        json.dumps(
            {"meta": ann.meta, "checkpoints": ann.checkpoints},
            ensure_ascii=False,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, out / f"{name}.json")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen-run-id", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--samples-per-problem", type=int)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, help="default: SLURM_ARRAY_TASK_ID, or 0 if unset")
    ap.add_argument("--templates", default="deer", help="comma-separated probe templates")
    ap.add_argument("--no-eat", action="store_true")
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--cached-token-cap", type=int, default=100_000)
    ap.add_argument("--limit", type=int, help="annotate at most this many traces")
    ap.add_argument("--min-tokens", type=int, default=0, help="skip shorter traces")
    ap.add_argument("--stop-after-s", type=float, help="start no new trace after this long")
    ap.add_argument("--out-name", default="annot", help="output folder under the run tag")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.time()
    cfg = load_registry_entry(args.gen_run_id)
    root = run_root(cfg, args.tag)
    traces = select_traces(list(iter_generations(root)), args.samples_per_problem)
    traces = [t for t in traces if t["gen_tokens"] >= args.min_tokens]
    shard = args.shard
    if shard is None:
        shard = shard_index(None) if "SLURM_ARRAY_TASK_ID" in os.environ else 0
    mine = traces[shard :: args.shards]
    out = root / args.out_name / f"shard-{shard:03d}"
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in mine if not (out / f"{trace_name(t)}.json").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(traces)} traces, shard {shard}/{args.shards}: {len(todo)} to do -> {out}")
    if not todo:
        return

    import torch
    from transformers import AutoTokenizer

    from bob.runtime.hf import Runtime
    from bob.signals.annotate import CANDIDATE_LAYERS, Annotator, AnnotatorConfig

    tok = AutoTokenizer.from_pretrained(cfg.model.id, revision=cfg.model.revision)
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
        templates=tuple(args.templates.split(",")),
        eat=not args.no_eat,
        grid=args.grid,
        cached_token_cap=args.cached_token_cap,
    )
    annotator = Annotator(rt, tok, [EOS_ID], acfg)
    runinfo.write_json(
        out / "manifest.json",
        {
            "gen_run_id": cfg.run_id,
            "tag": args.tag,
            "args": vars(args),
            "annotator": {k: v for k, v in acfg.__dict__.items() if k != "detector"},
            "detector": acfg.detector.__dict__,
            "git": runinfo.git_info(),
            "libraries": runinfo.library_versions(),
            "gpus": runinfo.gpu_info(),
            "slurm": runinfo.slurm_info(),
            "n_traces_shard": len(mine),
        },
    )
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


if __name__ == "__main__":
    main()
