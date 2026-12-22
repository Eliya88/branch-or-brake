"""Overthinking tokens and outcome efficiency of the CoT logs (spec E, Objective 3).

    python -m bob.analysis.overthinking --run p2-math500-gen [--resamples 10000]

For each annotated trace, finds the first logged position (detector checkpoint or grid point)
whose answer probe is correct. Everything generated after it is overthinking. Probes are
spaced, so the true first-correct point lies after the previous (wrong) probe and at or before
the first correct one. Every quantity is therefore an interval:

* `late`: first correct answer at the first correct probe (least overthinking),
* `early`: right after the previous logged position (most overthinking).

The final answer (at EOS, or the B.4 forced answer of a truncated trace) counts as the last
observation, at the end of the trace, so a trace whose only correct answer is the final one
has no overthinking in the `late` bound. Invalid probes (no box, empty, hedged) are wrong.

Outcome efficiency (Chen et al.) is mean(sigma * T_first / T): T is the trace length and sigma
is 1 when some answer of the trace, probe or final, is correct. `outcome_efficiency_final`
sets sigma to the final answer's correctness instead.

A first correct probe can be a lucky guess the trace leaves again. `settled` repeats the
analysis with the first position from which every later probe and the final answer are
correct, which is the conservative reading of "the model already had the answer".

When the frozen brake's replay is there (`p4_replay_traces.parquet`, on the pilot
`calibration_traces.parquet`), the report adds how many of the overthinking tokens the brake
removes on the same traces (reasoning and final tokens only, probe cost excluded).

Means are over all traces unless a key says otherwise. Intervals are 95% problem-clustered
bootstrap. Output: `analysis/overthinking.json` and `analysis/overthinking_traces.parquet`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from bob.analysis.branch_sweep_report import BRAKE_CONFIG
from bob.analysis.features import KEY
from bob.analysis.p5_report import N_RESAMPLES, subsets
from bob.analysis.review_diag import boot_stats, final_correct, wmean, wratio
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry

TEMPLATE = "deer"
KINDS = ("first", "settled")


def first_correct(
    positions: Sequence[int], correct: Sequence[bool], final: bool, length: int
) -> dict[str, float]:
    """`first_*` and `settled_*` bounds (tokens needed) of one trace, NaN when never correct."""
    pos = [*positions, length]
    ok = [*map(bool, correct), bool(final)]
    first = next((i for i, c in enumerate(ok) if c), None)
    settled = None
    for i in range(len(ok) - 1, -1, -1):
        if not ok[i]:
            break
        settled = i
    out: dict[str, float] = {}
    for kind, i in zip(KINDS, (first, settled), strict=True):
        out[f"{kind}_late"] = np.nan if i is None else float(pos[i])
        out[f"{kind}_early"] = np.nan if i is None else float(pos[i - 1] if i else 0)
    return out


def trace_table(cp: pd.DataFrame, traces: pd.DataFrame, template: str = TEMPLATE) -> pd.DataFrame:
    """One row per annotated trace with its length, final correctness and bounds."""
    cp = cp.sort_values([*KEY, "position"])
    ok = cp[f"{template}_correct"].eq(1) & cp[f"{template}_valid"].astype(bool)
    groups = {
        k: (g.position.to_numpy(), g.ok.to_numpy())
        for k, g in cp.assign(ok=ok)[[*KEY, "position", "ok"]].groupby(list(KEY))
    }
    tr = traces.assign(final_correct=final_correct(traces).eq(1))
    empty = (np.array([], int), np.array([], bool))
    rows = []
    for r in tr.itertuples():
        pos, c = groups.get((r.problem_id, r.seed, r.sample_idx), empty)
        keep = pos < r.gen_tokens
        rows.append(first_correct(pos[keep], c[keep], r.final_correct, r.gen_tokens))
    cols = [*KEY, "level", "gen_tokens", "finished", "final_correct"]
    return pd.concat([tr[cols].reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def add_brake(t: pd.DataFrame, replay: pd.DataFrame) -> pd.DataFrame:
    """Adds `brake_tokens`: reasoning plus final tokens under the frozen brake."""
    m, c = BRAKE_CONFIG
    b = replay[(replay.method == m) & (replay.config == c)]
    b = b.assign(brake_tokens=b.g_reason + b.g_final)[[*KEY, "brake_tokens"]]
    out = t.merge(b, on=list(KEY), how="left", validate="one_to_one")
    if out.brake_tokens.isna().any():
        raise ValueError("the frozen brake replay does not cover every annotated trace")
    return out


def summarize(t: pd.DataFrame, n_boot: int, seed: int = 0) -> dict[str, Any]:
    length = t.gen_tokens.to_numpy(float)
    fin = t.final_correct.to_numpy(bool)
    stats: dict[str, Any] = {}
    for kind in KINDS:
        has = t[f"{kind}_late"].notna().to_numpy()
        stats[f"{kind}/reached_rate"] = wmean(has.astype(float))
        for bound in ("late", "early"):
            need = t[f"{kind}_{bound}"].to_numpy(float)
            over = np.where(has, length - need, 0.0)
            eff = np.where(has, need / length, 0.0)
            k = f"{kind}/{bound}"
            stats[f"{k}/overthinking_tokens"] = wmean(over)
            stats[f"{k}/overthinking_tokens_if_reached"] = wmean(over, has)
            stats[f"{k}/overthinking_share"] = wratio(over, length)
            stats[f"{k}/outcome_efficiency"] = wmean(eff)
            if kind == "first":
                stats[f"{k}/outcome_efficiency_final"] = wmean(np.where(fin, eff, 0.0))
            if "brake_tokens" in t:
                left = np.where(has, np.maximum(t.brake_tokens.to_numpy(float) - need, 0.0), 0.0)
                stats[f"{k}/overthinking_tokens_left_by_brake"] = wmean(left)
                stats[f"{k}/overthinking_removed_by_brake"] = wratio(over - left, over)
    return {
        "n_traces": len(t),
        "n_problems": int(t.problem_id.nunique()),
        "mean_tokens": float(length.mean()),
        "final_accuracy": float(fin.mean()),
        "reached_but_final_wrong": int((t.first_late.notna() & ~t.final_correct).sum()),
        "stats": boot_stats(t.problem_id.to_numpy(), stats, n_boot, seed),
    }


def report(t: pd.DataFrame, dataset: str, n_boot: int, seed: int = 0) -> dict[str, Any]:
    levels = {
        p: None if pd.isna(lv) else int(lv)
        for p, lv in t.drop_duplicates("problem_id").set_index("problem_id").level.items()
    }
    groups = subsets(dataset, sorted(levels), None if dataset == "aime" else levels)
    return {
        g: summarize(t[t.problem_id.isin(ids)].reset_index(drop=True), n_boot, seed)
        for g, ids in groups.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="annotated P-Gen run")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.run)
    a = run_root(cfg, args.tag) / "analysis"
    cols = [*KEY, "position", f"{TEMPLATE}_correct", f"{TEMPLATE}_valid"]
    t = trace_table(
        pd.read_parquet(a / "checkpoints.parquet", columns=cols),
        pd.read_parquet(a / "traces.parquet"),
    )
    for name in ("p4_replay_traces.parquet", "calibration_traces.parquet"):
        if (a / name).exists():
            t = add_brake(t, pd.read_parquet(a / name))
            break
    result = {
        "run_id": cfg.run_id,
        "template": TEMPLATE,
        "n_resamples": args.resamples,
        "groups": report(t, cfg.dataset.name, args.resamples),
    }
    runinfo.write_json(a / "overthinking.json", result)
    t.to_parquet(a / "overthinking_traces.parquet", index=False)
    print(f"{cfg.run_id}: late bound (least) to early bound (most overthinking)")
    for g, r in result["groups"].items():
        for kind in KINDS:
            v = {
                (b, k): r["stats"][f"{kind}/{b}/{k}"]["value"]
                for b in ("late", "early")
                for k in ("overthinking_tokens", "overthinking_share", "outcome_efficiency")
            }
            print(
                f"{g:5s} {kind:7s} n {r['n_traces']:4d} tok {r['mean_tokens']:6.0f} reached "
                f"{r['stats'][f'{kind}/reached_rate']['value']:.3f} over "
                f"{v['late', 'overthinking_tokens']:6.0f}-{v['early', 'overthinking_tokens']:6.0f} "
                f"share {v['late', 'overthinking_share']:.3f}-"
                f"{v['early', 'overthinking_share']:.3f} outcome eff "
                f"{v['late', 'outcome_efficiency']:.3f}-{v['early', 'outcome_efficiency']:.3f}"
            )


if __name__ == "__main__":
    main()
