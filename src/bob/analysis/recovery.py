"""Branch recovery, within the tree and against the brake-only run (spec E, Objective 3).

    python -m bob.analysis.recovery --runs p5-aime-s1 p5-aime-s2 p5-aime-s3 [--method bob]

* Within-tree: the voted answer is correct and only non-root branches found it. A pruned root
  never answered, so it did not find it, but it might have. Those are counted apart
  (`root_pruned`). `lost_in_vote` is the mirror: the root was right and the vote is wrong.
* Counterfactual: (problem, seed) pairs the method solves and the paired online brake-only
  run does not (`won`), next to the pairs it loses (`lost`).

The two runs share the root's random stream but not every token (bf16 batch effects), so a
problem that never branched can also differ. The counterfactual counts are split by whether
the method branched: `unbranched` flips cannot come from branching and show the noise level.

A run without a brake-only method (MATH L1-3) gets the within-tree counts only.

Output: `analysis/recovery.json` under the first run.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from scipy.stats import binomtest

from bob.analysis.branch_sweep_report import grade_rows
from bob.analysis.p5_report import KEY, load_method
from bob.analysis.review_diag import exact_ci
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root
from bob.orchestration.registry import load_registry_entry

RECOVERED = ("recovered", "recovered_root_pruned")


def within_tree(r: dict[str, Any]) -> str | None:
    """`recovered`, `recovered_root_pruned`, `lost_in_vote`, or None for one graded result."""
    if r["n_branches"] <= 1:
        return None
    root = next(b for b in r["branches"] if b["parent_id"] is None)
    pruned = root["stop_reason"] == "pruned"
    root_ok = bool(root["correct"]) and not pruned
    if r["correct"] and not root_ok:
        return "recovered_root_pruned" if pruned else "recovered"
    if root_ok and not r["correct"]:
        return "lost_in_vote"
    return None


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"n": k, "rate": k / n if n else None, "exact_ci": exact_ci(k, n)}


def recovery(
    rows: Sequence[dict[str, Any]], brake: Sequence[dict[str, Any]] | None
) -> dict[str, Any]:
    """Counts over graded results. `brake` are the graded results of the paired run."""
    kinds = {tuple(r[k] for k in KEY): within_tree(r) for r in rows}
    n = len(rows)
    n_branched = sum(r["n_branches"] > 1 for r in rows)
    count = {k: sum(v == k for v in kinds.values()) for k in (*RECOVERED, "lost_in_vote")}
    total = sum(count[k] for k in RECOVERED)
    out: dict[str, Any] = {
        "n": n,
        "n_branched": n_branched,
        "within_tree": {
            "recovered": total,
            "root_answered_wrong": count["recovered"],
            "root_pruned": count["recovered_root_pruned"],
            "lost_in_vote": count["lost_in_vote"],
            "of_all": _rate(total, n),
            "of_branched": _rate(total, n_branched),
            "keys": sorted(list(k) for k, v in kinds.items() if v in RECOVERED),
        },
    }
    if not brake:
        return {**out, "counterfactual": None}
    base = {tuple(r[k] for k in KEY): bool(r["correct"]) for r in brake}
    pairs = [(r, base[k]) for r in rows if (k := tuple(r[x] for x in KEY)) in base]
    cf: dict[str, Any] = {"n_pairs": len(pairs)}
    subs = {
        "all": pairs,
        "branched": [(r, b) for r, b in pairs if r["n_branches"] > 1],
        "unbranched": [(r, b) for r, b in pairs if r["n_branches"] <= 1],
    }
    for name, sub in subs.items():
        won = sum(bool(r["correct"]) and not b for r, b in sub)
        lost = sum(b and not r["correct"] for r, b in sub)
        p = float(binomtest(won, won + lost).pvalue) if won + lost else None
        cf[name] = {"n": len(sub), "won": won, "lost": lost, "sign_test_p": p}
    cf["recovery_rate"] = _rate(cf["all"]["won"], sum(not b for _, b in pairs))
    cf["won_and_within_tree"] = sum(not b and within_tree(r) in RECOVERED for r, b in pairs)
    return {**out, "counterfactual": cf}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--method", default="bob")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if len(set(args.runs)) != len(args.runs):
        raise SystemExit("a run is listed twice")

    result: dict[str, Any] = {"method": args.method, "runs": {}}
    pooled: list[dict[str, Any]] = []
    pooled_brake: list[dict[str, Any]] = []
    for run in args.runs:
        cfg = load_registry_entry(run)
        gold = {p.problem_id: p.gold for p in load_problems(cfg)}
        rows, _ = load_method(run_root(cfg, args.tag) / args.method)
        brake, _ = load_method(run_root(cfg, args.tag) / "brake")
        grade_rows(rows, gold, args.workers)
        if brake:
            grade_rows(brake, gold, args.workers)
        result["runs"][run] = recovery(rows, brake)
        pooled += rows
        pooled_brake += brake
    blocks = dict(result["runs"])
    if len(args.runs) > 1:
        result["pooled"] = blocks["pooled"] = recovery(pooled, pooled_brake)
    out = run_root(load_registry_entry(args.runs[0]), args.tag) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "recovery.json", result)
    for name, r in blocks.items():
        w, c = r["within_tree"], r["counterfactual"]
        print(
            f"{name}: n {r['n']} branched {r['n_branched']} | within-tree {w['recovered']} "
            f"(root pruned {w['root_pruned']}), lost in vote {w['lost_in_vote']}"
        )
        if c:
            s = ", ".join(
                f"{k} {c[k]['won']} won / {c[k]['lost']} lost of {c[k]['n']}"
                for k in ("all", "branched", "unbranched")
            )
            print(f"  vs brake: {s}")


if __name__ == "__main__":
    main()
