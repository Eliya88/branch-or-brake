"""H3: does any baseline operating point dominate frozen Branch-or-Brake (spec E)?

    python -m bob.analysis.h3_pareto [--resamples 10000]

A point dominates when its accuracy is at least Branch-or-Brake's and its mean generated
tokens are at most Branch-or-Brake's, with one of the two strict. The comparison uses point
estimates, over every baseline operating point of a benchmark:

* every P4 replay configuration on the test logs (ours brake-only, DEER, Dynasor, EAT) and
  replayed CoT, from `p4_replay_traces.parquet`,
* Majority@N over all logged samples, from `p4_replay.json`,
* online EAGer-style and online brake-only, from the P5 runs' `p5_problems.parquet`, when
  the method ran on every run of the benchmark.

The entropy-only gate (row 10) is an ablation of Branch-or-Brake, not a baseline, so it is
left out. Accuracies are means over problems (of per-problem means over seeds and samples).
Each dominating point with a per-problem table also gets the paired bootstrap of `p5_report`.
Replays and online runs share problems but not traces, so the pairing is by problem only.

Output: `analysis/h3_pareto.json` under the first P5 run of the first benchmark (or `--out`).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bob.analysis.h2_pooled import pool_runs
from bob.analysis.p5_report import COT_LOGS, N_RESAMPLES, paired_bootstrap
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry

# The P5 runs that together cover each benchmark.
ONLINE_RUNS = {
    "math500": ("p5-math13-s1", "p5-math45-s1"),
    "aime": ("p5-aime-s1", "p5-aime-s2", "p5-aime-s3"),
}
BASELINES = ("eager", "brake")
# One operating point: per-problem table, or (accuracy, tokens) when only the means exist.
Point = pd.DataFrame | tuple[float, float]


def means(p: Point) -> tuple[float, float]:
    if isinstance(p, pd.DataFrame):
        return float(p.correct.mean()), float(p.total_generated.mean())
    return float(p[0]), float(p[1])


def dominates(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """(accuracy, tokens) a dominates b: no worse on both, better on one."""
    return a[0] >= b[0] and a[1] <= b[1] and a != b


def frontier(points: dict[str, Point]) -> list[dict[str, Any]]:
    """The non-dominated points, by increasing tokens."""
    out, best = [], -1.0
    for name, (acc, tok) in sorted(
        ((k, means(p)) for k, p in points.items()), key=lambda r: (r[1][1], -r[1][0])
    ):
        if acc > best:
            out.append({"point": name, "accuracy": acc, "tokens": tok})
            best = acc
    return out


def replay_points(traces: pd.DataFrame, report: dict[str, Any]) -> dict[str, Point]:
    """Every replayed configuration (CoT included) and Majority@N of one P4 report."""
    frozen = set(report["frozen"].items())
    df = traces.assign(correct=traces.correct.astype(float))
    out: dict[str, Point] = {}
    for (m, c), g in df.groupby(["method", "config"]):
        tag = " (frozen)" if (m, c) in frozen else ""
        out[f"replay {m} {c}{tag}"] = g.groupby("problem_id")[["correct", "total_generated"]].mean()
    for n, v in report["majority_at_n"].items():
        out[f"Majority@{n}"] = (v["accuracy"], v["mean_total_generated"])
    return out


def online_tables(frames: Sequence[pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Per-problem tables of the methods present in every run of one benchmark."""
    common = set.intersection(*(set(f.method) for f in frames)) - {"cot"}
    pooled = pool_runs([("", f[f.method.isin(common)]) for f in frames])
    return {m: t.set_axis(t.index.str.removeprefix("/")) for m, t in pooled.items()}


def h3(
    bob: pd.DataFrame, points: dict[str, Point], n_resamples: int = N_RESAMPLES
) -> dict[str, Any]:
    ref = means(bob)
    rows = []
    for name, p in points.items():
        acc, tok = means(p)
        if not dominates((acc, tok), ref):
            continue
        row: dict[str, Any] = {
            "point": name,
            "accuracy": acc,
            "tokens": tok,
            "d_accuracy": acc - ref[0],
            "d_tokens_rel": tok / ref[1] - 1,
        }
        if isinstance(p, pd.DataFrame):
            row["bootstrap"] = paired_bootstrap(p, bob, n_resamples)
        rows.append(row)
    rows.sort(key=lambda r: (-r["accuracy"], r["tokens"]))
    return {
        "bob": {"accuracy": ref[0], "tokens": ref[1], "n_problems": len(bob)},
        "n_points": len(points),
        "n_dominating": len(rows),
        "supported": not rows,
        "dominating": rows,
        "baseline_frontier": frontier(points),
        "points": {
            k: dict(zip(("accuracy", "tokens"), means(p), strict=True)) for k, p in points.items()
        },
    }


def load_benchmark(dataset: str, tag: str) -> tuple[pd.DataFrame, dict[str, Point]]:
    a = run_root(load_registry_entry(COT_LOGS[dataset]), tag) / "analysis"
    report = json.loads((a / "p4_replay.json").read_text(encoding="utf-8"))
    points = replay_points(pd.read_parquet(a / "p4_replay_traces.parquet"), report)
    online = online_tables(
        [
            pd.read_parquet(
                run_root(load_registry_entry(r), tag) / "analysis" / "p5_problems.parquet"
            )
            for r in ONLINE_RUNS[dataset]
        ]
    )
    for m in BASELINES:
        if m in online:
            points[f"online {m}"] = online[m]
    return online["bob"], points


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    result: dict[str, Any] = {"n_resamples": args.resamples, "benchmarks": {}}
    for d in ONLINE_RUNS:
        bob, points = load_benchmark(d, args.tag)
        result["benchmarks"][d] = h3(bob, points, args.resamples)
    first = next(iter(ONLINE_RUNS.values()))[0]
    out = args.out or run_root(load_registry_entry(first), args.tag) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "h3_pareto.json", result)
    for d, r in result["benchmarks"].items():
        b = r["bob"]
        print(
            f"{d}: BoB acc {b['accuracy']:.4f} tok {b['tokens']:,.0f} n {b['n_problems']}, "
            f"{r['n_dominating']} of {r['n_points']} baseline points dominate"
        )
        for x in r["dominating"]:
            ci = x.get("bootstrap", {}).get("d_accuracy_ci95")
            s = "" if ci is None else f" [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"
            print(
                f"  {x['point']:44s} acc {x['accuracy']:.4f} tok {x['tokens']:8,.0f} "
                f"dacc {100 * x['d_accuracy']:+.1f} pp{s} tok {100 * x['d_tokens_rel']:+.0f}%"
            )


if __name__ == "__main__":
    main()
