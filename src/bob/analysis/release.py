"""Build the small public logs in `released/` from the full run directories.

    python -m bob.analysis.release [--out released] [--workers 8] [--parts restart]

The full logs (generated text, token ids, hidden-state features) are gigabytes and stay on
cluster storage. The main table needs only one outcome per sample, so this writes four
gzipped CSV files without any problem text or generated text:

* `cot.csv.gz`: every logged CoT sample (8 per MATH-500 problem, 16 per AIME problem, 2 per
  MATH-500 problem for the Qwen3-8B transfer test, benchmark `math500-qwen3`) with its extracted answer, correctness and token count. Also feeds Majority@N.
* `replay.csv.gz`: every replayed brake-side configuration (`bob.analysis.p4_replay`), one row
  per problem, averaged over the annotated traces (4 per MATH-500 problem, 8 per AIME problem,
  2 for Qwen3-8B).
* `online.csv.gz`: every online test result (`bob.orchestration.branch_sweep`) with the voted
  answer, correctness and token counts. A method is released for a run only when the run has
  all its results, so an ablation that is still running is left out.
* `restart.csv.gz`: every sample of the 2025-2026 contests run (4 per problem), braked and in full,
  the input of the H4 test (`bob.analysis.restart`). `extracted` is the logged answer Majority@N
  uses, `cot_answer` the normalized one the restart rule uses, empty for a truncated trace.

`--parts` rebuilds only the named files and keeps the others.

It then writes `main_table.json`, the numbers `python -m bob.analysis.reproduce --check`
compares against.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from bob.analysis.branch_sweep_report import grade_rows
from bob.analysis.h3_pareto import ONLINE_RUNS
from bob.analysis.p5_report import COT_LOGS, KEY, load_cot, load_method, n_expected
from bob.analysis.reproduce import (
    COT,
    EXPECTED,
    ONLINE,
    RELEASED,
    REPLAY,
    RESTART,
    TRANSFER,
    load,
    reproduce,
)
from bob.orchestration import runinfo
from bob.orchestration.branch_sweep import FROZEN_METHODS
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root
from bob.orchestration.registry import load_registry_entry

PARTS = {"cot": COT, "replay": REPLAY, "online": ONLINE, "restart": RESTART}
LOGS = {**COT_LOGS, TRANSFER: "p6-qwen3-math500-gen"}
COT_COLUMNS = [
    "benchmark",
    "problem_id",
    "level",
    "seed",
    "sample_idx",
    "gen_tokens",
    "truncated",
    "extracted",
    "correct",
]
ONLINE_COLUMNS = [
    "run_id",
    "benchmark",
    "method",
    "problem_id",
    "level",
    "seed",
    "sample_idx",
    "answer",
    "correct",
    "any_branch_correct",
    "stop_reason",
    "n_branches",
    "n_pruned",
    "g_reason",
    "g_probe",
    "g_final",
    "total_generated",
]

RESTART_RUN = "p7-contests-gen"
RESTART_COLUMNS = [
    "problem_id",
    "seed",
    "sample_idx",
    "answer",
    "correct",
    "tokens",
    "fallback",
    "stop_reason",
    "cot_answer",
    "cot_correct",
    "gen_tokens",
    "truncated",
    "extracted",
    "extracted_correct",
]


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Gzipped CSV without a timestamp, so the same logs give the same file."""
    df.to_csv(path, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})


def cot_rows(tag: str) -> pd.DataFrame:
    frames = []
    for benchmark in LOGS:
        run_id, rows = load_cot(benchmark, tag, LOGS)
        cfg = load_registry_entry(run_id)
        n = n_expected(cfg, len({r["problem_id"] for r in rows}))
        if not rows or len(rows) != n:
            raise SystemExit(f"{run_id}: {len(rows)} samples, expected {n}")
        frames.append(pd.DataFrame(rows).assign(benchmark=benchmark))
    df = pd.concat(frames, ignore_index=True)
    # A grader failure is stored as None and counts as wrong, as in the reports.
    df["correct"] = df.correct.eq(True).astype(int)
    df["truncated"] = df.truncated.eq(True).astype(int)
    df["level"] = df.level.astype("Int64")
    return df[COT_COLUMNS].sort_values(["benchmark", "problem_id", "seed", "sample_idx"])


def replay_rows(tag: str) -> pd.DataFrame:
    frames = []
    for benchmark, run_id in LOGS.items():
        a = run_root(load_registry_entry(run_id), tag) / "analysis"
        report = json.loads((a / "p4_replay.json").read_text(encoding="utf-8"))
        frozen = set(report["frozen"].items()) | {("cot", "cot")}
        df = pd.read_parquet(a / "p4_replay_traces.parquet")
        df = df.assign(correct=df.correct.astype(float))
        t = (
            df.groupby(["method", "config", "problem_id"])
            .agg(
                n_traces=("correct", "size"),
                correct=("correct", "mean"),
                total_generated=("total_generated", "mean"),
            )
            .reset_index()
        )
        t.insert(0, "benchmark", benchmark)
        t.insert(3, "frozen", [int(k in frozen) for k in zip(t.method, t.config, strict=True)])
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def online_rows(tag: str, workers: int) -> pd.DataFrame:
    frames = []
    for benchmark, runs in ONLINE_RUNS.items():
        for run_id in runs:
            cfg = load_registry_entry(run_id)
            problems = load_problems(cfg)
            gold = {p.problem_id: p.gold for p in problems}
            expected = n_expected(cfg, len(problems))
            for m in FROZEN_METHODS:
                rows, _ = load_method(run_root(cfg, tag) / m)
                n = len({tuple(r[k] for k in KEY) for r in rows})
                if n != expected or len(rows) != expected:
                    print(f"{run_id}/{m}: {n} of {expected} results, not released")
                    continue
                grade_rows(rows, gold, workers)
                frames.append(
                    pd.DataFrame(rows).assign(run_id=run_id, benchmark=benchmark, method=m)
                )
    df = pd.concat(frames, ignore_index=True)
    df["correct"] = df.correct.astype(int)
    df["any_branch_correct"] = df.any_branch_correct.astype(int)
    df["level"] = df.level.astype("Int64")
    return df[ONLINE_COLUMNS].sort_values(["run_id", "method", "problem_id", "seed", "sample_idx"])


def restart_rows(tag: str) -> pd.DataFrame:
    key = ["problem_id", "seed", "sample_idx"]
    df = pd.read_parquet(
        run_root(load_registry_entry(RESTART_RUN), tag) / "analysis" / "restart_samples.parquet"
    )
    _, rows = load_cot("contests", tag, {"contests": RESTART_RUN})
    logged = pd.DataFrame(rows)[[*key, "gen_tokens", "truncated", "extracted", "correct"]]
    logged = logged.rename(columns={"correct": "extracted_correct"})
    out = df.merge(logged, on=key, how="outer", validate="one_to_one", indicator=True)
    if not (out._merge == "both").all() or not (out.gen_tokens == out.cot_tokens).all():
        raise SystemExit(f"{RESTART_RUN}: the analysed samples do not match the logs")
    for c in ("correct", "cot_correct", "extracted_correct", "truncated"):
        out[c] = out[c].eq(True).astype(int)
    out["fallback"] = out.fallback.astype("boolean").astype("Int64")
    return out[RESTART_COLUMNS].sort_values(key)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--out", type=Path, default=RELEASED)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    build = {
        "cot": lambda: cot_rows(args.tag),
        "replay": lambda: replay_rows(args.tag),
        "online": lambda: online_rows(args.tag, args.workers),
        "restart": lambda: restart_rows(args.tag),
    }
    for part in args.parts:
        write_csv(build[part](), args.out / PARTS[part])
    # Computed from the files just written, not from memory, so a loss in the CSV would show.
    runinfo.write_json(args.out / EXPECTED, reproduce(load(args.out)))
    for name in (*PARTS.values(), EXPECTED):
        print(f"{args.out / name}: {(args.out / name).stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
