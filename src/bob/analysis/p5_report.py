"""P5 report: score the online test runs (rows 6, 7b, 8, 9) against the CoT logs and each other.

    python -m bob.analysis.p5_report --run p5-aime-s1 [--workers 8]

Reads every FREEZE-1 method found under the run (`bob`, `eager`, `brake`, written by
`bob.orchestration.branch_sweep --method`), grades the voted answers and every branch's
answer, and compares:

* each method against CoT from the P-Gen logs of the same benchmark (`COT_LOGS`), restricted
  to the run's problems. As in H1, the CoT comparator per problem is its mean accuracy (and
  mean generated tokens) over all logged samples. Differences are reported as accuracy
  points and as the relative change in mean generated tokens, with the H1 thresholds
  (>= 25% fewer tokens, CI lower bound of the accuracy difference >= -2 pp) as flags. H1
  itself is defined on MATH-500.
* the online methods against each other on the problems both completed: Branch-or-Brake vs
  brake-only (H2, one-sided) and Branch-or-Brake vs EAGer-style. The methods share the
  per-sample seeds, so the pairs are per (problem, seed, sample).

Statistics follow spec E: a paired bootstrap over problems with 10,000 resamples. Results
are first averaged per problem over seeds and samples, which is the problem-clustered
bootstrap. AIME is reported pooled and per year, MATH pooled, per level and per level band.
`p_one_sided` is the fraction of resamples whose difference is <= 0 (the H2 p-value when the
first method is Branch-or-Brake). The H2 test pooled over benchmarks and seeds is
`bob.analysis.h2_pooled`.

The report runs on partial results too: `complete` says whether each method has every
(problem, seed, sample), and comparisons use only the problems present in both sides.
Timing and memory come from each shard's manifest.

Output: `<run>/<tag>/analysis/p5_report.json` and `p5_problems.parquet` (one row per
problem and method, CoT included).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bob.analysis.branch_sweep_report import grade_rows, session_stats, summarize_config
from bob.orchestration import runinfo
from bob.orchestration.branch_sweep import FROZEN_METHODS, RESULTS
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root, shard_dir
from bob.orchestration.registry import RunConfig, load_registry_entry
from bob.orchestration.smoke import SAMPLES

COT_LOGS = {"aime": "p2-aime-gen", "math500": "p2-math500-gen"}
N_RESAMPLES = 10_000
H1_TOKEN_CUT = 0.25  # >= 25% fewer generated tokens than CoT
H1_ACC_LOW = -0.02  # CI lower bound of the accuracy difference >= -2 pp
# (first, second): the first method's accuracy minus the second's. bob-bob_entropy is the
# row 10 gate ablation (does the probe condition in the branch rule earn its place).
# bob-bob_noprune is row 11 (do pruning and the weighted vote earn theirs). It changes both at
# once: `accuracy_group_conf_vote` of bob_noprune gives the weighted vote on unpruned branches.
PAIRS = (
    ("bob", "brake"),
    ("bob", "eager"),
    ("eager", "brake"),
    ("bob", "bob_entropy"),
    ("bob", "bob_noprune"),
)
KEY = ("problem_id", "seed", "sample_idx")


def cot_table(samples: Sequence[dict[str, Any]], problem_ids: set[str]) -> pd.DataFrame:
    """Per-problem CoT mean accuracy, tokens and truncation over the logged samples."""
    df = pd.DataFrame(samples)
    df = df[df.problem_id.isin(problem_ids)]
    return (
        df.assign(
            correct=df.correct.eq(True).astype(float), truncated=df.truncated.eq(True).astype(float)
        )
        .groupby("problem_id")
        .agg(
            correct=("correct", "mean"),
            total_generated=("gen_tokens", "mean"),
            truncated=("truncated", "mean"),
            n_samples=("correct", "size"),
        )
    )


def method_table(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Per-problem means of a graded online method over its seeds and samples."""
    df = pd.DataFrame(
        [
            {
                "problem_id": r["problem_id"],
                "correct": float(r["correct"]),
                "total_generated": r["total_generated"],
                "n_branches": r["n_branches"],
            }
            for r in rows
        ]
    )
    return df.groupby("problem_id").agg(
        correct=("correct", "mean"),
        total_generated=("total_generated", "mean"),
        n_branches=("n_branches", "mean"),
        n_samples=("correct", "size"),
    )


def paired_bootstrap(
    a: pd.DataFrame,
    b: pd.DataFrame,
    n_resamples: int = N_RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap over the problems in both tables (indexed by problem_id): accuracy
    difference a - b and relative change of mean generated tokens a / b - 1."""
    ids = sorted(set(a.index) & set(b.index))
    n = len(ids)
    if n == 0:
        return {"n_problems": 0}
    acc_a, acc_b = a.loc[ids, "correct"].to_numpy(), b.loc[ids, "correct"].to_numpy()
    tok_a = a.loc[ids, "total_generated"].to_numpy(float)
    tok_b = b.loc[ids, "total_generated"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    d_acc = acc_a[idx].mean(1) - acc_b[idx].mean(1)
    d_tok = tok_a[idx].mean(1) / tok_b[idx].mean(1) - 1
    lo, hi = np.quantile(d_acc, [0.025, 0.975])
    tlo, thi = np.quantile(d_tok, [0.025, 0.975])
    return {
        "n_problems": n,
        "accuracy_a": float(acc_a.mean()),
        "accuracy_b": float(acc_b.mean()),
        "d_accuracy": float(acc_a.mean() - acc_b.mean()),
        "d_accuracy_ci95": [float(lo), float(hi)],
        "p_one_sided": float((d_acc <= 0).mean()),
        "tokens_a": float(tok_a.mean()),
        "tokens_b": float(tok_b.mean()),
        "d_tokens_rel": float(tok_a.mean() / tok_b.mean() - 1),
        "d_tokens_rel_ci95": [float(tlo), float(thi)],
    }


LEVEL_BANDS = {"L1-3": (1, 2, 3), "L4-5": (4, 5)}


def subsets(
    dataset: str, problem_ids: Sequence[str], levels: dict[str, int | None] | None = None
) -> dict[str, set[str]]:
    """Problem subsets to report: all, plus each year on AIME (ids start with the year), and
    on MATH each level present (`L1`..`L5`) and each level band with more than one level
    present (`L1-3`, `L4-5`) when `levels` (problem id -> level) is given."""
    out = {"all": set(problem_ids)}
    if dataset == "aime":
        for y in sorted({p[:4] for p in problem_ids}):
            out[y] = {p for p in problem_ids if p.startswith(y)}
    if levels:
        present = sorted({levels[p] for p in problem_ids if levels.get(p) is not None})
        if len(present) > 1:
            for lv in present:
                out[f"L{lv}"] = {p for p in problem_ids if levels.get(p) == lv}
            for band, lvs in LEVEL_BANDS.items():
                ids = {p for p in problem_ids if levels.get(p) in lvs}
                if len({levels[p] for p in ids}) > 1 and ids != out["all"]:
                    out[band] = ids
    return out


def h1_flags(cmp: dict[str, Any]) -> dict[str, bool] | None:
    if not cmp.get("n_problems"):
        return None
    return {
        "tokens_cut_ge_25pct": cmp["d_tokens_rel"] <= -H1_TOKEN_CUT,
        "d_accuracy_ci_low_ge_minus_2pp": cmp["d_accuracy_ci95"][0] >= H1_ACC_LOW,
    }


def compare(
    tables: dict[str, pd.DataFrame],
    cot: pd.DataFrame,
    groups: dict[str, set[str]],
    n_resamples: int = N_RESAMPLES,
) -> dict[str, Any]:
    """Every method vs CoT and the PAIRS against each other, per problem subset."""
    out: dict[str, Any] = {}
    for g, ids in groups.items():
        sub = {m: t[t.index.isin(ids)] for m, t in tables.items()}
        c = cot[cot.index.isin(ids)]
        vs_cot = {}
        for m, t in sub.items():
            r = paired_bootstrap(t, c, n_resamples)
            vs_cot[m] = {**r, "h1_flags": h1_flags(r)}
        pairs = {
            f"{x}-{y}": paired_bootstrap(sub[x], sub[y], n_resamples)
            for x, y in PAIRS
            if x in sub and y in sub
        }
        out[g] = {"vs_cot": vs_cot, "pairs": pairs}
    return out


def load_cot(
    dataset: str, tag: str, logs: dict[str, str] = COT_LOGS
) -> tuple[str, list[dict[str, Any]]]:
    cot_cfg = load_registry_entry(logs[dataset])
    rows = [
        r
        for k in range(cot_cfg.shards)
        for r in runinfo.read_jsonl(shard_dir(cot_cfg, tag, k) / SAMPLES)
    ]
    return cot_cfg.run_id, rows


def load_method(d: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    shards = sorted(d.glob("shard-*"))
    rows = [r for s in shards for r in runinfo.read_jsonl(s / RESULTS)]
    manifests = [
        json.loads((s / "manifest.json").read_text(encoding="utf-8"))
        for s in shards
        if (s / "manifest.json").exists()
    ]
    return rows, manifests


def n_expected(cfg: RunConfig, n_problems: int) -> int:
    return n_problems * len(cfg.sampling.seeds) * cfg.sampling.n_samples


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="registry id of the online run")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.run)
    root = run_root(cfg, args.tag)
    problems = load_problems(cfg)
    gold = {p.problem_id: p.gold for p in problems}
    ids = [p.problem_id for p in problems]
    levels = {p.problem_id: p.level for p in problems}
    expected = n_expected(cfg, len(problems))
    cap = 2 * cfg.sampling.max_new_tokens

    cot_run, cot_rows = load_cot(cfg.dataset.name, args.tag)
    cot = cot_table(cot_rows, set(ids))

    methods, tables, per_problem = {}, {}, []
    for m in FROZEN_METHODS:
        rows, manifests = load_method(root / m)
        if not rows:
            continue
        grade_rows(rows, gold, args.workers)
        keys = {tuple(r[k] for k in KEY) for r in rows}
        methods[m] = {
            **summarize_config(rows, expected, cap),
            **session_stats(manifests),
            "n_results": len(rows),
            "n_expected": expected,
            "complete": len(keys) == expected and len(rows) == expected,
            "n_duplicate": len(rows) - len(keys),
            "seeds": sorted({r["seed"] for r in rows}),
            "frozen": sorted({str(mf["settings"].get("frozen")) for mf in manifests}),
            "commits": sorted({s["git"]["commit"] for mf in manifests for s in mf["sessions"]}),
        }
        tables[m] = method_table(rows)
        per_problem.append(tables[m].reset_index().assign(method=m))
    per_problem.append(cot.reset_index().assign(method="cot"))

    report = {
        "run_id": cfg.run_id,
        "dataset": cfg.dataset.name,
        "n_problems": len(problems),
        "seeds": list(cfg.sampling.seeds),
        "n_samples": cfg.sampling.n_samples,
        "n_resamples": args.resamples,
        "cot": {
            "run_id": cot_run,
            "n_problems": len(cot),
            "n_traces": int(cot.n_samples.sum()),
            "accuracy": float(cot.correct.mean()),
            "mean_total_generated": float(cot.total_generated.mean()),
            "truncation_rate": float((cot.truncated * cot.n_samples).sum() / cot.n_samples.sum()),
        },
        "methods": methods,
        "comparisons": compare(tables, cot, subsets(cfg.dataset.name, ids, levels), args.resamples),
    }
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "p5_report.json", report)
    pd.concat(per_problem, ignore_index=True).to_parquet(out / "p5_problems.parquet", index=False)
    print(_table(report))


def _ci(x: Sequence[float]) -> str:
    return f"[{x[0]:+.3f}, {x[1]:+.3f}]"


def _table(report: dict[str, Any]) -> str:
    c = report["cot"]
    lines = [
        (
            f"{report['run_id']}: {report['n_problems']} problems, seeds {report['seeds']}, "
            f"{report['n_resamples']} resamples"
        ),
        (
            f"cot   ({c['run_id']}, {c['n_traces']} traces) acc {c['accuracy']:.4f} "
            f"tok {c['mean_total_generated']:7.0f} trunc {c['truncation_rate']:.3f}"
        ),
    ]
    for m, r in report["methods"].items():
        lines.append(
            f"{m:5s} n {r['n_results']}/{r['n_expected']} acc {r['accuracy']:.4f} oracle "
            f"{r['oracle_accuracy']:.4f} tok {r['mean_total_generated']:7.0f} "
            f"br {r['mean_branches']:.2f} ({r['branched_rate']:.2f}) pruned {r['mean_pruned']:.2f} "
            f"GPU-h {r['gpu_hours']:.2f} peak {r.get('peak_alloc_gib', np.nan):.1f} GiB"
        )
    for g, cmp in report["comparisons"].items():
        lines.append(f"-- {g}")
        for m, r in cmp["vs_cot"].items():
            if not r.get("n_problems"):
                continue
            lines.append(
                f"  {m:5s} vs cot  n {r['n_problems']:3d} dacc {r['d_accuracy']:+.4f} "
                f"{_ci(r['d_accuracy_ci95'])} dtok {r['d_tokens_rel']:+.3f} "
                f"{_ci(r['d_tokens_rel_ci95'])} H1 flags {r['h1_flags']}"
            )
        for name, r in cmp["pairs"].items():
            if not r.get("n_problems"):
                continue
            lines.append(
                f"  {name:11s} n {r['n_problems']:3d} dacc {r['d_accuracy']:+.4f} "
                f"{_ci(r['d_accuracy_ci95'])} p1 {r['p_one_sided']:.3f} "
                f"dtok {r['d_tokens_rel']:+.3f}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
