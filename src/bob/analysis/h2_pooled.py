"""H2 pooled over benchmarks and seeds: Branch-or-Brake vs brake-only online (spec E).

    python -m bob.analysis.h2_pooled --runs p5-math45-s1 p5-aime-s1 [--resamples 10000]
    python -m bob.analysis.h2_pooled --runs p5-math13-s1 p5-math45-s1  # full MATH-500, H1

Reads each run's `analysis/p5_problems.parquet` (written by `bob.analysis.p5_report`, one row
per problem and method with the per-problem mean over that run's seeds and samples) and pools
them: runs of the same benchmark with different seeds are merged per problem (weighted by
each run's sample count, so every (seed, sample) counts once), then the benchmarks are
concatenated, keyed by `dataset/problem_id`. The test is the paired bootstrap over problems
of `p5_report` (10,000 resamples, clustered by problem): `p_one_sided` for `bob-brake` is
the H2 p-value. Every problem weighs the same, so MATH L4-5 (262 problems) outweighs AIME
(60); each benchmark is also reported alone.

Each method is also compared with CoT (the P-Gen logs, as in `p5_report`), with the H1
flags. Runs that split one benchmark by level (MATH L1-3 + L4-5) combine into the full
benchmark, which is how H1 is scored on MATH-500. CoT rows are the same logs in every run
of a benchmark, so they are taken once per problem.

Runs must not overlap: two runs of the same benchmark that share a seed must not share a
problem, so no (benchmark, seed, problem) is counted twice. Only problems every compared
method has are used. A run whose report says a method is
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

from bob.analysis.p5_report import N_RESAMPLES, PAIRS, h1_flags, paired_bootstrap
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


def check_overlap(runs: Sequence[tuple[str, str, Sequence[int], set[str]]]) -> None:
    """Refuse runs (run_id, dataset, seeds, problem ids) that would count a (dataset, seed,
    problem) twice: same run listed twice, or two runs sharing a seed and a problem."""
    for i, (ra, da, sa, pa) in enumerate(runs):
        for rb, db, sb, pb in runs[i + 1 :]:
            if da != db:
                continue
            seeds, probs = set(sa) & set(sb), pa & pb
            if seeds and probs:
                raise ValueError(
                    f"{ra} and {rb} overlap: {da} seeds {sorted(seeds)} on {len(probs)} problems"
                )


def pool_cot(frames: Sequence[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """CoT per `dataset/problem_id`, taken once (every run of a benchmark reads the same logs)."""
    df = pd.concat(
        [f.assign(key=d + "/" + f.problem_id.astype(str)) for d, f in frames], ignore_index=True
    )
    return df.drop_duplicates("key").set_index("key")[["correct", "total_generated", "n_samples"]]


def h2_tests(
    tables: dict[str, pd.DataFrame],
    n_resamples: int = N_RESAMPLES,
    cot: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """PAIRS on all pooled problems and per benchmark (the key prefix), and with `cot` each
    method vs CoT with the H1 flags under `vs_cot`."""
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
        if cot is not None:
            c = cot if ids is None else cot[cot.index.isin(ids)]
            vs = {}
            for m, t in sub.items():
                r = paired_bootstrap(t, c, n_resamples)
                vs[m] = {**r, "h1_flags": h1_flags(r)}
            out[g]["vs_cot"] = vs
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="P5 run ids with a p5_report")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    frames, cot_frames, runs, incomplete, seen = [], [], [], [], []
    for run in args.runs:
        cfg = load_registry_entry(run)
        a = run_root(cfg, args.tag) / "analysis"
        report = json.loads((a / "p5_report.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(a / "p5_problems.parquet")
        frames.append((cfg.dataset.name, df[df.method != "cot"]))
        cot_frames.append((cfg.dataset.name, df[df.method == "cot"]))
        seen.append(
            (
                run,
                cfg.dataset.name,
                report["seeds"],
                set(df.loc[df.method != "cot", "problem_id"].astype(str)),
            )
        )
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
    check_overlap(seen)
    tables = pool_runs(frames)
    cot = pool_cot(cot_frames)
    result = {
        "runs": runs,
        "incomplete": incomplete,
        "n_resamples": args.resamples,
        "weighting": "equal per problem",
        "n_problems": {
            d: int(cot.index.str.startswith(d + "/").sum()) for d in {s[1] for s in seen}
        },
        "tests": h2_tests(tables, args.resamples, cot),
    }
    out = args.out or run_root(load_registry_entry(args.runs[0]), args.tag) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "h2_pooled.json", result)
    print(f"runs {args.runs}, incomplete {incomplete or 'none'}")
    for g, pairs in result["tests"].items():
        for m, r in pairs.get("vs_cot", {}).items():
            if not r.get("n_problems"):
                continue
            lo, hi = r["d_accuracy_ci95"]
            print(
                f"{g:8s} {m:5s} vs cot n {r['n_problems']:3d} dacc {r['d_accuracy']:+.4f} "
                f"[{lo:+.3f}, {hi:+.3f}] dtok {r['d_tokens_rel']:+.3f} H1 {r['h1_flags']}"
            )
        for name, r in pairs.items():
            if name == "vs_cot" or not r.get("n_problems"):
                continue
            lo, hi = r["d_accuracy_ci95"]
            print(
                f"{g:8s} {name:11s} n {r['n_problems']:3d} dacc {r['d_accuracy']:+.4f} "
                f"[{lo:+.3f}, {hi:+.3f}] p1 {r['p_one_sided']:.3f} dtok {r['d_tokens_rel']:+.3f}"
            )


if __name__ == "__main__":
    main()
