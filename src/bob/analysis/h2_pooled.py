"""H2 pooled over benchmarks and seeds: Branch-or-Brake vs brake-only online (spec E).

    python -m bob.analysis.h2_pooled --runs p5-math45-s1 p5-aime-s1 [--resamples 10000]

Reads each run's `analysis/p5_problems.parquet` (written by `bob.analysis.p5_report`, one row
per problem and method with the per-problem mean over that run's seeds and samples) and pools
them: runs of the same benchmark with different seeds are merged per problem (weighted by
each run's sample count, so every (seed, sample) counts once), then the benchmarks are
concatenated, keyed by `dataset/problem_id`. The test is the paired bootstrap over problems
of `p5_report` (10,000 resamples, clustered by problem): `p_one_sided` for `bob-brake` is
the H2 p-value. Every problem weighs the same, so MATH L4-5 (262 problems) outweighs AIME
(60); each benchmark is also reported alone.

Only problems every compared method has are used. A run whose report says a method is
incomplete is listed under `incomplete`, and the test still runs on what is there.

Output: `analysis/h2_pooled.json` under the first run (or `--out`).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bob.analysis.p5_report import N_RESAMPLES, PAIRS, paired_bootstrap
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry


def pool_runs(frames: Sequence[tuple[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Per method, one row per `dataset/problem_id`: correct and total_generated averaged
    over every run's samples (weighted by n_samples)."""
    rows = []
    for dataset, df in frames:
        rows.append(df.assign(key=dataset + "/" + df.problem_id.astype(str)))
    df = pd.concat(rows, ignore_index=True)
    df = df.assign(w_correct=df.correct * df.n_samples, w_tokens=df.total_generated * df.n_samples)
    g = df.groupby(["method", "key"])[["w_correct", "w_tokens", "n_samples"]].sum()
    g = g.assign(correct=g.w_correct / g.n_samples, total_generated=g.w_tokens / g.n_samples)
    return {
        str(m): t.droplevel("method")[["correct", "total_generated", "n_samples"]]
        for m, t in g.groupby(level="method")
    }


def h2_tests(
    tables: dict[str, pd.DataFrame], n_resamples: int = N_RESAMPLES
) -> dict[str, dict[str, Any]]:
    """PAIRS on all pooled problems and per benchmark (the key prefix)."""
    datasets = sorted({k.split("/", 1)[0] for t in tables.values() for k in t.index})
    groups: dict[str, set[str] | None] = {"pooled": None}
    for d in datasets:
        groups[d] = {k for t in tables.values() for k in t.index if k.startswith(d + "/")}
    out: dict[str, dict[str, Any]] = {}
    for g, ids in groups.items():
        sub = {m: (t if ids is None else t[t.index.isin(ids)]) for m, t in tables.items()}
        out[g] = {
            f"{x}-{y}": paired_bootstrap(sub[x], sub[y], n_resamples)
            for x, y in PAIRS
            if x in sub and y in sub
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="P5 run ids with a p5_report")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    frames, runs, incomplete = [], [], []
    for run in args.runs:
        cfg = load_registry_entry(run)
        a = run_root(cfg, args.tag) / "analysis"
        report = json.loads((a / "p5_report.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(a / "p5_problems.parquet")
        frames.append((cfg.dataset.name, df[df.method != "cot"]))
        for m, r in report["methods"].items():
            if not r["complete"]:
                incomplete.append(f"{run}/{m}")
        runs.append(
            {
                "run_id": run,
                "dataset": cfg.dataset.name,
                "seeds": report["seeds"],
                "methods": {
                    m: {"n_results": r["n_results"], "complete": r["complete"]}
                    for m, r in report["methods"].items()
                },
            }
        )
    tables = pool_runs(frames)
    result = {
        "runs": runs,
        "incomplete": incomplete,
        "n_resamples": args.resamples,
        "weighting": "equal per problem",
        "tests": h2_tests(tables, args.resamples),
    }
    out = args.out or run_root(load_registry_entry(args.runs[0]), args.tag) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "h2_pooled.json", result)
    print(f"runs {args.runs}, incomplete {incomplete or 'none'}")
    for g, pairs in result["tests"].items():
        for name, r in pairs.items():
            if not r.get("n_problems"):
                continue
            lo, hi = r["d_accuracy_ci95"]
            print(
                f"{g:8s} {name:11s} n {r['n_problems']:3d} dacc {r['d_accuracy']:+.4f} "
                f"[{lo:+.3f}, {hi:+.3f}] p1 {r['p_one_sided']:.3f} dtok {r['d_tokens_rel']:+.3f}"
            )


if __name__ == "__main__":
    main()
