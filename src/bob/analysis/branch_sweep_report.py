"""Row 6a report: grade the online branch sweep and pick a configuration per method.

    python -m bob.analysis.branch_sweep_report [--workers 8]

Grades every configuration's voted answer (and, as a diagnostic, every branch's answer)
against the pilot gold, then applies the P3 rule per method: the configuration with the
fewest mean generated tokens among those with accuracy >= CoT accuracy - 1 point, else the
most accurate one. The CoT and FREEZE-1 brake references come from the pilot calibration
replay (`calibration_traces.parquet`) on the same 40 problems, 4 logged samples each, so
they are less noisy than the sweep's single sample per problem. Report the pick and leave
the final choice to the pre-registration note: 40 problems at one sample cannot separate
configurations a few points apart.

The rule favours configurations that barely branch, so the report also gives, per
configuration: the branched rate, accuracy against the brake reference, oracle accuracy (any
unpruned branch correct), how often every ballot got the same `group_conf` weight (siblings
sharing a low-confidence prefix), and the accuracy the same branches would get voting by
`own_group_conf` instead (recomputed from the logged answers, no new run).

Problems stopped by the problem cap can end slightly over it (the step that crosses it, plus
forced answers), so the report gives the count of such stops and the largest overshoot.

Timing and memory come from each shard's manifest (the early Gate G3 check).

The pick runs over every configuration (passes 1 and 2). `chosen_pass1` repeats it over
pass 1 alone, so the note can show what the extra pass changed.

Output: `<row6a run>/<tag>/analysis/row6a_report.json`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bob.aggregate.vote import Ballot, vote
from bob.analysis.calibrate import ACC_MARGIN, choose
from bob.grading.grader import Grader
from bob.orchestration import runinfo
from bob.orchestration.branch_sweep import GRID_SOURCE, RESULTS, RUN_ID
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root
from bob.orchestration.registry import load_registry_entry

BRAKE_CONFIG = ("ours", "det+tc_K2_l0.998_g128")


def revote(r: dict[str, Any], weight_key: str) -> bool:
    """Whether the problem's branches, voting with `weight_key` weights, pick a correct
    answer. Uses each branch's graded `correct` flag."""
    bs = [b for b in r["branches"] if b["stop_reason"] != "pruned"]
    ballots = [
        Ballot(b["branch_id"], b["answer"], b["normalized"], float(b.get(weight_key) or 0.0))
        for b in bs
    ]
    v = vote(ballots)
    if v.normalized is None:
        return False
    # The reported answer is the lowest-id counted ballot with the winning normalized answer.
    ids = {x.branch_id for x in ballots if x.normalized == v.normalized and x.weight > 0}
    winner = min((b for b in bs if b["branch_id"] in ids), key=lambda b: b["branch_id"])
    return bool(winner["correct"])


def same_weights(r: dict[str, Any], weight_key: str = "group_conf") -> bool | None:
    """Every ballot of a multi-ballot problem has the same weight (None: fewer than 2)."""
    ws = [
        b.get(weight_key)
        for b in r["branches"]
        if b["stop_reason"] != "pruned" and b["normalized"] is not None
    ]
    if len(ws) < 2:
        return None
    return all(w == ws[0] for w in ws)


def summarize_config(rows: Sequence[dict[str, Any]], n_expected: int, cap: int) -> dict[str, Any]:
    """Metrics of one configuration. Each row is a graded problem result."""
    df = pd.DataFrame(rows)
    processed = df.total_generated + df.probe_prompt_tokens
    capped = [r for r in rows if any(b.get("cap") == "problem" for b in r["branches"])]
    multi = [x for x in (same_weights(r) for r in rows) if x is not None]
    return {
        "n": len(df),
        "complete": len(df) == n_expected,
        "accuracy": float(df.correct.mean()),
        "oracle_accuracy": float(df.any_branch_correct.mean()),
        "mean_total_generated": float(df.total_generated.mean()),
        "mean_total_processed": float(processed.mean()),
        "mean_g_reason": float(df.g_reason.mean()),
        "mean_g_probe": float(df.g_probe.mean()),
        "mean_g_final": float(df.g_final.mean()),
        "mean_branches": float(df.n_branches.mean()),
        "branched_rate": float((df.n_branches > 1).mean()),
        "mean_pruned": float(df.n_pruned.mean()),
        "mean_vote_margin": float(df.vote_margin.mean()),
        "accuracy_by_level": {
            str(k): float(v) for k, v in df.groupby("level").correct.mean().items()
        },
        "stop_reasons": {k: int(v) for k, v in df.stop_reason.value_counts().items()},
        "max_total_generated": int(df.total_generated.max()),
        "n_problem_cap_stops": len(capped),
        "max_over_problem_cap": max(0, int(df.total_generated.max()) - cap),
        "n_multi_ballot": len(multi),
        "same_group_conf_rate": float(np.mean(multi)) if multi else None,
        # Equals `accuracy` for runs that voted by group_conf. For bob_noprune (uniform vote)
        # it shows what the frozen vote would give on the same unpruned branches.
        "accuracy_group_conf_vote": float(np.mean([revote(r, "group_conf") for r in rows])),
        "accuracy_own_group_conf_vote": float(np.mean([revote(r, "own_group_conf") for r in rows])),
    }


def session_stats(manifests: Sequence[dict[str, Any]]) -> dict[str, Any]:
    sessions = [s for m in manifests for s in m["sessions"] if "wall_s" in s]
    if not sessions:
        return {"gpu_hours": 0.0}
    wall = sum(s["wall_s"] for s in sessions)
    gen = sum(s["generated"] for s in sessions)
    done = sum(s["n_done"] for s in sessions)
    return {
        "gpu_hours": wall / 3600,
        "gpu_s_per_problem": wall / done if done else None,
        "generated_tok_per_s": gen / wall if wall > 0 else None,
        "peak_alloc_gib": max(s["peak_alloc_gib"] for s in sessions),
        "peak_nvidia_smi_mib": max((s.get("peak_nvidia_smi_mib") or 0) for s in sessions),
    }


def references(pilot_root: Path, problem_ids: set[str]) -> dict[str, Any]:
    df = pd.read_parquet(pilot_root / "analysis" / "calibration_traces.parquet")
    df = df[df.problem_id.isin(problem_ids)]
    out = {}
    for name, (method, config) in {"cot": ("cot", "cot"), "brake": BRAKE_CONFIG}.items():
        d = df[(df.method == method) & (df.config == config)]
        out[name] = {
            "config": config,
            "n_traces": len(d),
            "n_problems": int(d.problem_id.nunique()),
            "accuracy": float(d.correct.mean()),
            "mean_total_generated": float(d.total_generated.mean()),
            "mean_total_processed": float(d.total_processed.mean()),
        }
    return out


def grade_rows(rows: list[dict[str, Any]], gold: dict[str, str], workers: int) -> None:
    pairs: list[tuple[str, str]] = []
    for r in rows:
        pairs.append((r["answer"] or "", gold[r["problem_id"]]))
        for b in r["branches"]:
            pairs.append((b["answer"] or "", gold[r["problem_id"]]))
    with Grader(workers) as g:
        res = iter(g.grade_many(pairs))
    for r in rows:
        r["correct"] = next(res).correct
        flags = []
        for b in r["branches"]:
            b["correct"] = next(res).correct
            if b["stop_reason"] != "pruned":
                flags.append(b["correct"])
        r["any_branch_correct"] = any(flags)
        r["vote_margin"] = r["vote"]["margin"]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(RUN_ID)
    root = run_root(cfg, args.tag)
    problems = load_problems(cfg)
    gold = {p.problem_id: p.gold for p in problems}
    pilot_root = run_root(load_registry_entry(GRID_SOURCE), args.tag)
    grid = json.loads((pilot_root / "analysis" / "branch_grid.json").read_text(encoding="utf-8"))
    cap = 2 * cfg.sampling.max_new_tokens
    refs = references(pilot_root, set(gold))
    floor = refs["cot"]["accuracy"] - ACC_MARGIN

    results, per_problem = [], []
    for entry in grid["configs"]:
        d = root / entry["name"]
        rows = [r for s in sorted(d.glob("shard-*")) for r in runinfo.read_jsonl(s / RESULTS)]
        manifests = [
            json.loads((s / "manifest.json").read_text(encoding="utf-8"))
            for s in sorted(d.glob("shard-*"))
            if (s / "manifest.json").exists()
        ]
        if not rows:
            print(f"{entry['name']}: no results yet")
            continue
        grade_rows(rows, gold, args.workers)
        results.append(
            {
                "method": entry["method"],
                "name": entry["name"],
                "pass": entry.get("pass", 1),
                "candidate": True,
                "params": entry["branch"] or entry["eager"],
                **summarize_config(rows, len(problems), cap),
                **session_stats(manifests),
            }
        )
        results[-1]["accuracy_minus_brake"] = results[-1]["accuracy"] - refs["brake"]["accuracy"]
        per_problem += [
            {
                "config": entry["name"],
                **{
                    k: r[k]
                    for k in (
                        "problem_id",
                        "level",
                        "correct",
                        "any_branch_correct",
                        "total_generated",
                        "n_branches",
                        "n_pruned",
                        "stop_reason",
                    )
                },
            }
            for r in rows
        ]
    report = {
        "run_id": cfg.run_id,
        "n_problems": len(problems),
        "references": refs,
        "accuracy_floor": floor,
        "grid": {k: v for k, v in grid.items() if k != "configs"},
        "chosen": choose(results, floor) if results else {},
        "chosen_pass1": choose([r for r in results if r["pass"] == 1], floor) if results else {},
        "configs": results,
    }
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "row6a_report.json", report)
    if per_problem:
        pd.DataFrame(per_problem).to_parquet(out / "row6a_problems.parquet", index=False)
    print(_table(report))


def _table(report: dict[str, Any]) -> str:
    lines = []
    for name, r in report["references"].items():
        lines.append(
            f"{name:6s} (logs, {r['n_traces']} traces) acc {r['accuracy']:.4f} "
            f"tok {r['mean_total_generated']:7.0f}"
        )
    lines.append(f"floor {report['accuracy_floor']:.4f}")
    for r in report["configs"]:
        lines.append(
            f"p{r['pass']} {r['name']:26s} n {r['n']:2d} acc {r['accuracy']:.4f} oracle "
            f"{r['oracle_accuracy']:.4f} tok {r['mean_total_generated']:7.0f} "
            f"br {r['mean_branches']:.2f} ({r['branched_rate']:.2f}) "
            f"pruned {r['mean_pruned']:.2f} own-vote {r['accuracy_own_group_conf_vote']:.4f} "
            f"GPU-h {r['gpu_hours']:.2f} peak {r.get('peak_alloc_gib', np.nan):.1f} GiB"
        )
    lines.append("chosen: " + json.dumps(report["chosen"]))
    lines.append("chosen, pass 1 only: " + json.dumps(report["chosen_pass1"]))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
