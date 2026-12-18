"""Review diagnostics D1-D7 (spec E, Objective 3, added Dec 18 after the proposal review).

CPU only, on existing logs, descriptive. Nothing here changes a frozen threshold, and no
result of it may be used to retune anything.

Stages (each one CPU job):

  signals  D1 per-signal AUROC/AUPRC (raw and within causal position deciles), D3 wording
           disagreement by relative position (pilot only), D5 drift regimes (plus, on the
           pilot, the `drift<p25` diagnostic brake against the frozen brake), and the
           checkpoint-level self-correction rate after k agreeing wrong probes.
           Reads `analysis/checkpoints.parquet`, `traces.parquet` and, on the pilot,
           `calibration_traces.parquet` of a P-Gen run.
  gates    D2 brake gate ladder (k>=2 -> +conf>=0.998 -> +</think>, the frozen brake) and the
           P4 frozen baselines, with the non-terminal stop split and gross/net savings, by
           level or year. D4 wrong-stop export for hand labelling and signal profiles of
           false vs correct brakes. Replays the annotated traces of a P-Gen run.
  drift    Follow-up to D5 (pilot only): the `drift<p25` diagnostic brake against the same rule
           without the drift arm (`det_K3_l0.995_g128`). Where the drift arm fired first,
           the regime at its stop against the position-matched checkpoint mix.
  fork     D6 (a) lock-in classification of branched P5 problems with a wrong vote and
           (b) Majority@N and Brake-Maj@N interpolated at BoB's token count, plus the D7
           go/no-go check. Brake-Maj@N is also given with group_conf-weighted votes (BoB's vote
           weight), which breaks the 1-1 ties of the unweighted Brake-Maj@2. Needs the `gates` stage of the CoT log first (Brake-Maj@N votes
           over its frozen-brake replays).

D7 itself (mid-trace backtracking) is an optional GPU FREEZE-2 experiment and is not run
here. The `fork` stage only reports whether its preconditions hold.

Usage (cluster, as CPU jobs):
  slurm/submit.sh --cpu --job-name=rd-sig -- python -m bob.analysis.review_diag signals --run p2-pilot-gen
  slurm/submit.sh --cpu --job-name=rd-gates -- python -m bob.analysis.review_diag gates --run p2-aime-gen
  slurm/submit.sh --cpu --job-name=rd-drift -- python -m bob.analysis.review_diag drift --run p2-pilot-gen
  slurm/submit.sh --cpu --job-name=rd-fork -- python -m bob.analysis.review_diag fork --run p5-aime-s1

Output: `<run>/<tag>/analysis/review_<stage>.json`, plus `review_gates_traces.parquet` and
`review_d4_wrong_stops.jsonl` (gates).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta

from bob.analysis.branch_sweep_report import BRAKE_CONFIG, grade_rows
from bob.analysis.calibrate import SELECTORS, Config, Trace, answer_correct, load_traces
from bob.analysis.features import KEY
from bob.analysis.objective2 import (
    _ranks,
    cluster_weights,
    derive,
    weighted_auprc,
    weighted_auroc,
)
from bob.analysis.p4_replay import MAX_SUBSETS, PILOT_RUN, frozen_configs, majority_at_n
from bob.analysis.p5_report import COT_LOGS, load_method, subsets
from bob.controller.baselines import EatParams
from bob.controller.policy import BrakeParams
from bob.grading.extract import normalize_answer
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root
from bob.orchestration.registry import load_registry_entry
from bob.replay.replay import is_detector, replay, replay_eat

LAYER = 18  # FREEZE-1 drift layer
TEMPLATE = "deer"
N_STRATA = 10
SIGNALS = (
    "conf_geo",
    "conf_min",
    "stability",
    "think_close",
    "ent_mean",
    "ent_p90",
    "eat",
    "log_eat_var",
    f"cdrift_L{LAYER}",
    f"drift_L{LAYER}",
    "group_conf",
    "log_pos",  # reference: position alone
)
TARGETS = ("y_correct", "y1", "y2", "y_benefit", "y_harm")
LADDER = ("k2", "k3", "k2+conf", "k2+conf+tc")  # the last one is the frozen brake
EARLY = ("brake", "eat")
NEAR_START = 0.1  # D7 hint only: lock-in onset before 10% of the fork prefix counts as t~0
GATES_TRACES = "review_gates_traces.parquet"
WRONG_CLASSES = (
    "shared_prefix_lockin",
    "divergent_failure",
    "vote_loss",
    "shared_wrong_other",
    "no_answer",
)

nan = float("nan")


# ---------------------------------------------------------------- metrics


def stratified_auroc(
    y: np.ndarray, inv: np.ndarray, n_u: int, strata: np.ndarray, n_s: int, w: np.ndarray
) -> float:
    """Weighted AUROC that counts only (positive, negative) pairs inside one stratum.

    Equals the pair-weighted mean of the per-stratum AUROCs. Exact with ties."""
    idx = strata * n_u + inv
    m = n_s * n_u
    pos = np.bincount(idx, weights=w * y, minlength=m).reshape(n_s, n_u)
    neg = np.bincount(idx, weights=w * (1 - y), minlength=m).reshape(n_s, n_u)
    below = np.cumsum(neg, axis=1) - neg
    den = (pos.sum(1) * neg.sum(1)).sum()
    if den == 0:
        return nan
    return float((pos * (below + 0.5 * neg)).sum() / den)


def _interval(x: Sequence[float]) -> list[float] | None:
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def _num(v: float) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


def plain(x: Any) -> Any:
    """JSON-safe copy: numpy scalars and arrays become Python values."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def exact_ci(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """Clopper-Pearson interval of k successes in n."""
    if n == 0:
        return None
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def wmean(x: np.ndarray, mask: np.ndarray | None = None) -> Callable[[np.ndarray], float]:
    """Weighted mean of x over mask, as a function of the bootstrap weights."""
    m = np.ones(len(x), bool) if mask is None else np.asarray(mask, bool)
    xv = np.where(m, np.asarray(x, float), 0.0)
    mf = m.astype(float)

    def f(w: np.ndarray) -> float:
        s = (w * mf).sum()
        return float((w * xv).sum() / s) if s > 0 else nan

    return f


def wratio(a: np.ndarray, b: np.ndarray) -> Callable[[np.ndarray], float]:
    """sum(w a) / sum(w b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)

    def f(w: np.ndarray) -> float:
        d = (w * b).sum()
        return float((w * a).sum() / d) if d > 0 else nan

    return f


def boot_stats(
    groups: np.ndarray,
    stats: dict[str, Callable[[np.ndarray], float]],
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Point value and problem-clustered 95% interval of each statistic."""
    groups = np.asarray(groups)
    ones = np.ones(len(groups))
    boots: dict[str, list[float]] = {k: [] for k in stats}
    if len(groups):
        for w in cluster_weights(groups, n_boot, seed):
            for k, f in stats.items():
                boots[k].append(f(w))
    return {
        k: {"value": _num(f(ones)) if len(groups) else None, "ci": _interval(boots[k])}
        for k, f in stats.items()
    }


def signal_metrics(
    s: np.ndarray,
    ys: dict[str, np.ndarray],
    strata: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """AUROC (raw and within strata) and AUPRC of one score against each target.

    Rows where the score or the target is missing are dropped per target. Every call with
    the same `groups` and `seed` draws the same problem resamples, so intervals of
    different signals are paired."""
    s = np.asarray(s, float)
    strata = np.asarray(strata, int)
    n_s = int(strata.max()) + 1 if len(strata) else 1
    prep = {}
    for t, y in ys.items():
        y = np.asarray(y, float)
        ok = np.isfinite(s) & np.isfinite(y)
        if ok.sum() == 0:
            prep[t] = None
            continue
        inv, n_u = _ranks(s[ok])
        prep[t] = (ok, y[ok], inv, n_u, strata[ok])

    def metrics(t, w):
        ok, y, inv, n_u, st = prep[t]
        wo = w[ok]
        return (
            weighted_auroc(y, inv, n_u, wo),
            stratified_auroc(y, inv, n_u, st, n_s, wo),
            weighted_auprc(y, inv, n_u, wo),
        )

    ones = np.ones(len(s))
    boot = {t: [] for t in ys if prep[t] is not None}
    for w in cluster_weights(np.asarray(groups), n_boot, seed):
        for t, acc in boot.items():
            acc.append(metrics(t, w))
    out: dict[str, Any] = {}
    for t in ys:
        if prep[t] is None:
            out[t] = {"n": 0}
            continue
        ok, y, *_ = prep[t]
        a, sa, pr = metrics(t, ones)
        b = np.array(boot[t]) if boot[t] else np.full((0, 3), nan)
        out[t] = {
            "n": int(ok.sum()),
            "n_problems": int(pd.Series(np.asarray(groups)[ok]).nunique()),
            "base_rate": float(y.mean()),
            "auroc": _num(a),
            "auroc_ci": _interval(b[:, 0]),
            "auroc_within_position": _num(sa),
            "auroc_within_position_ci": _interval(b[:, 1]),
            "auprc": _num(pr),
            "auprc_ci": _interval(b[:, 2]),
        }
    return out


def _signal_job(args) -> tuple[str, dict[str, Any]]:
    name, s, ys, strata, groups, n_boot, seed = args
    return name, signal_metrics(s, ys, strata, groups, n_boot, seed)


def run_signal_jobs(jobs: list[tuple], workers: int) -> dict[str, Any]:
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            return dict(ex.map(_signal_job, jobs))
    return dict(map(_signal_job, jobs))


# ---------------------------------------------------------------- checkpoint frame


def position_strata(position: pd.Series, n: int = N_STRATA) -> np.ndarray:
    """Deciles of the absolute position (tokens so far): causal, unlike relative position."""
    if len(position) == 0:
        return np.zeros(0, int)
    k = min(n, len(position))
    return pd.qcut(position.rank(method="first"), k, labels=False).to_numpy(int)


def relative_deciles(rel: pd.Series) -> np.ndarray:
    return np.clip((rel.to_numpy(float) * 10).astype(int), 0, 9)


def final_correct(traces: pd.DataFrame) -> pd.Series:
    """The trace's own grade if it finished, else the grade of its forced answer."""
    fin = traces.finished.fillna(False).astype(bool)
    own = pd.to_numeric(traces.correct, errors="coerce")
    forced = pd.to_numeric(traces.forced_correct, errors="coerce")
    return own.where(fin, forced).astype(float)


def signal_frame(
    cp: pd.DataFrame, traces: pd.DataFrame, template: str = TEMPLATE, layer: int = LAYER
) -> pd.DataFrame:
    """One row per detector checkpoint (checkpoint 0 dropped) with D1 signals and targets."""
    t = template
    cd = f"cdrift_L{layer}"
    f = derive(cp, cd, t).rename(columns={"drift": cd})
    cols = {
        f"drift_L{layer}": f"drift_L{layer}",
        "group_conf": "group_conf",
        f"{t}_think_close": "think_close",
        f"{t}_correct": "probe_correct",
        f"{t}_normalized": "answer",
    }
    extra = cp[cp.is_detector][[*KEY, "position", *cols]].rename(columns=cols)
    f = f.merge(extra, on=[*KEY, "position"], how="left", validate="one_to_one")
    tr = traces[[*KEY, "level", "gen_tokens"]].assign(final_correct=final_correct(traces))
    f = f.merge(tr, on=list(KEY), how="left", validate="many_to_one")
    valid = f.valid.astype(bool)
    f["answer"] = f.answer.where(valid, None)
    f["think_close"] = (f.think_close.fillna(False).astype(bool) & valid).astype(float)
    yc = pd.to_numeric(f.probe_correct, errors="coerce").where(valid, 0.0)
    f["y_correct"] = yc
    f["y_benefit"] = f.final_correct.where(yc == 0)
    f["y_harm"] = (1 - f.final_correct).where(yc == 1)
    f["rel_pos"] = f.position / f.gen_tokens
    f["stratum"] = position_strata(f.position)
    f["rel_decile"] = relative_deciles(f.rel_pos)
    return f


def regimes(f: pd.DataFrame) -> pd.Series:
    """D5 regime of each checkpoint row.

    settled: correct now and at every later checkpoint (Y1). stuck: valid and wrong now,
    final wrong, and every later valid probe gives this same answer. recovers: valid and
    wrong now, final correct. wandering: other valid wrong rows. Rows with an invalid probe
    or a correct but unsettled probe are "other"."""
    later_same = pd.Series(False, index=f.index)
    order = f.sort_values([*KEY, "position"])
    for _, g in order.groupby(list(KEY), sort=False):
        later: set[str] = set()
        flags = []
        for a in reversed(g.answer.tolist()):
            flags.append(a is not None and later <= {a})
            if a is not None:
                later.add(a)
        later_same.loc[g.index] = flags[::-1]
    valid = f.valid.astype(bool)
    wrong = valid & (f.y_correct == 0)
    out = pd.Series("other", index=f.index)
    out[wrong & (f.final_correct == 0)] = "wandering"
    out[wrong & (f.final_correct == 0) & later_same] = "stuck"
    out[wrong & (f.final_correct == 1)] = "recovers"
    out[f.y1 == 1] = "settled"
    return out


# ---------------------------------------------------------------- stage: signals


def d1_signals(f: pd.DataFrame, n_boot: int, seed: int, workers: int) -> dict[str, Any]:
    ys = {t: f[t].to_numpy(float) for t in TARGETS}
    groups = f.problem_id.to_numpy()
    jobs = [
        (s, f[s].to_numpy(float), ys, f.stratum.to_numpy(), groups, n_boot, seed)
        for s in SIGNALS
        if s in f
    ]
    return {
        "note": "AUROC > 0.5: higher signal means the target is more likely. Within-position "
        "AUROC counts only pairs inside one decile of tokens so far.",
        "n_rows": len(f),
        "n_traces": int(f[list(KEY)].drop_duplicates().shape[0]),
        "signals": run_signal_jobs(jobs, workers),
    }


def self_correction(f: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
    """Per trace: P(final correct | some checkpoint had a wrong valid answer agreed by k
    probes in a row). k = 1 is any wrong valid probe (the base rate)."""
    out = {}
    for k in (1, 2, 3):
        hit = f[(f.valid == 1) & (f.y_correct == 0) & (f.stability >= k)]
        tr = hit.groupby(list(KEY), as_index=False).agg(fc=("final_correct", "first"))
        tr = tr[tr.fc.notna()]
        out[f"k>={k}"] = {
            "n_traces": len(tr),
            **boot_stats(
                tr.problem_id.to_numpy(),
                {"p_final_correct": wmean(tr.fc.to_numpy(float))},
                n_boot,
                seed,
            )["p_final_correct"],
        }
    return out


def d3_wording(
    cp: pd.DataFrame, traces: pd.DataFrame, n_boot: int, seed: int
) -> dict[str, Any] | None:
    """Disagreement of the deer and dynasor probe answers by relative position decile."""
    if "dynasor_valid" not in cp:
        return None
    d = cp[cp.is_detector].merge(traces[[*KEY, "gen_tokens"]], on=list(KEY))
    dv, yv = d.deer_valid.astype(bool), d.dynasor_valid.astype(bool)
    rel = d.position / d.gen_tokens
    dec = relative_deciles(rel)
    both = (dv & yv).to_numpy()
    dis = (d.deer_normalized != d.dynasor_normalized).to_numpy() & both
    one = (dv ^ yv).to_numpy()
    groups = d.problem_id.to_numpy()
    stats = {
        "all": wmean(dis, both),
        "first_tenth": wmean(dis, both & (dec == 0)),
        "final_third": wmean(dis, both & (rel.to_numpy() >= 2 / 3)),
        **{f"decile_{i}": wmean(dis, both & (dec == i)) for i in range(10)},
        "one_valid_only": wmean(one),
    }
    return {
        "note": "Rate among detector checkpoints where both probes are valid. Stable "
        "Answers 4.2 reports 54% (first tenth) and 16% (near the end).",
        "n_both_valid": int(both.sum()),
        "n_by_decile": [int((both & (dec == i)).sum()) for i in range(10)],
        "rates": boot_stats(groups, stats, n_boot, seed),
    }


def d5_regimes(
    f: pd.DataFrame, n_boot: int, seed: int, workers: int
) -> tuple[dict[str, Any], pd.Series]:
    reg = regimes(f)
    groups = f.problem_id.to_numpy()
    ys = {
        "stuck_vs_settled": np.where(reg == "stuck", 1.0, np.where(reg == "settled", 0.0, nan)),
        "recovers_vs_stuck": np.where(reg == "recovers", 1.0, np.where(reg == "stuck", 0.0, nan)),
    }
    y1 = f.y1.to_numpy(float)
    by_dec = {f"y1_rel_decile_{i}": np.where(f.rel_decile == i, y1, nan) for i in range(10)}
    jobs = []
    for col in (f"cdrift_L{LAYER}", f"drift_L{LAYER}"):
        s = f[col].to_numpy(float)
        jobs.append((f"{col}:regimes", s, ys, f.stratum.to_numpy(), groups, n_boot, seed))
        zeros = np.zeros(len(f), int)
        jobs.append((f"{col}:y1_by_rel_decile", s, by_dec, zeros, groups, n_boot, seed))
    aurocs = run_signal_jobs(jobs, workers)
    means = {}
    for col in (f"cdrift_L{LAYER}", f"drift_L{LAYER}"):
        x = f[col].to_numpy(float)
        ok = np.isfinite(x)
        means[col] = boot_stats(
            groups,
            {
                r: wmean(x, ok & (reg == r).to_numpy())
                for r in ("settled", "stuck", "recovers", "wandering")
            },
            n_boot,
            seed,
        )
    return {
        "note": "Regimes per detector checkpoint, see `regimes`. AUROC < 0.5 for "
        "stuck_vs_settled means stuck rows have lower drift.",
        "counts": {k: int(v) for k, v in reg.value_counts().items()},
        "mean_drift": means,
        "auroc": aurocs,
    }, reg


def d5_pilot_brakes(cal: pd.DataFrame, f: pd.DataFrame, reg: pd.Series) -> dict[str, Any] | None:
    """Pilot traces the `drift<p25` diagnostic brake got wrong and the frozen brake right."""
    diag_names = sorted({c for c in cal.config.unique() if "drift<p25" in c})
    if not diag_names:
        return {"missing": "no drift<p25 configuration in calibration_traces.parquet"}
    k = list(KEY)
    diag = cal[cal.config == diag_names[0]][[*k, "correct", "stop_reason", "stop_position"]]
    frz = cal[(cal.method == BRAKE_CONFIG[0]) & (cal.config == BRAKE_CONFIG[1])][[*k, "correct"]]
    m = diag.merge(frz, on=k, suffixes=("_diag", "_frozen"))
    sel = m[~m.correct_diag.astype(bool) & m.correct_frozen.astype(bool)].copy()
    sel["stop_position"] = sel.stop_position.astype(float)
    rows = f.assign(regime=reg, position=f.position.astype(float))[[*k, "position", "regime"]]
    sel = sel.merge(
        rows.rename(columns={"position": "stop_position"}), on=[*k, "stop_position"], how="left"
    )
    sel["regime"] = sel.regime.fillna("not_a_detector_row")
    return {
        "config": diag_names[0],
        "n_diag_wrong_frozen_right": len(sel),
        "n_diag_right_frozen_wrong": int(
            (m.correct_diag.astype(bool) & ~m.correct_frozen.astype(bool)).sum()
        ),
        "regime_at_diag_stop": {k_: int(v) for k_, v in sel.regime.value_counts().items()},
        "stop_reason": {k_: int(v) for k_, v in sel.stop_reason.value_counts().items()},
        "traces": sel[[*k, "stop_reason", "stop_position", "regime"]].to_dict("records"),
    }


def drift_arm(cal: pd.DataFrame, f: pd.DataFrame, reg: pd.Series) -> dict[str, Any]:
    """The `drift<p25` diagnostic brake against the same rule without the drift arm.

    Both stop on k >= 3 agreeing probes. The diagnostic one also stops when drift stalled
    (an OR arm), so it never stops later. Where it stops first, the drift arm fired. The
    regime at those stops is compared with all detector rows reweighted to the same
    position deciles (the base mix a position-only rule would hit)."""
    k = list(KEY)
    names = sorted({c for c in cal.config.unique() if "drift<p25" in c})
    if not names:
        return {"missing": "no drift<p25 configuration in calibration_traces.parquet"}
    diag_name = names[0]
    base_name = "det_" + diag_name.split("_drift")[0]
    if base_name not in set(cal.config):
        return {"missing": f"no {base_name} configuration"}
    cols = [*k, "correct", "stop_reason", "stop_position"]
    cols += ["total_generated"] if "total_generated" in cal else []
    d = cal[cal.config == diag_name][cols]
    b = cal[cal.config == base_name][cols]
    m = d.merge(b, on=k, suffixes=("_d", "_b"), validate="one_to_one")
    ed = (m.stop_reason_d == "brake").to_numpy()
    eb = (m.stop_reason_b == "brake").to_numpy()
    pd_ = m.stop_position_d.astype(float).to_numpy()
    pb = m.stop_position_b.astype(float).to_numpy()
    fired = ed & (~eb | (pd_ < pb))
    cd, cb = m.correct_d.astype(bool).to_numpy(), m.correct_b.astype(bool).to_numpy()
    out: dict[str, Any] = {
        "diag_config": diag_name,
        "base_config": base_name,
        "n_traces": len(m),
        "accuracy": {"diag": float(cd.mean()), "base": float(cb.mean())},
        "n_drift_fired": int(fired.sum()),
        "n_same_stop": int((~fired).sum()),
        "fired": {
            "diag_right_base_wrong": int((fired & cd & ~cb).sum()),
            "diag_wrong_base_right": int((fired & ~cd & cb).sum()),
            "both_right": int((fired & cd & cb).sum()),
            "both_wrong": int((fired & ~cd & ~cb).sum()),
        },
        "check_unfired_identical": bool((cd[~fired] == cb[~fired]).all()),
    }
    if "total_generated_d" in m:
        td = m.total_generated_d.astype(float).to_numpy()
        tb = m.total_generated_b.astype(float).to_numpy()
        out["mean_tokens"] = {"diag": float(td.mean()), "base": float(tb.mean())}
        out["tokens_saved_where_fired"] = float((tb - td)[fired].sum())
    rows = f.assign(regime=reg)[[*k, "position", "regime", "stratum"]]
    rows = rows.assign(position=rows.position.astype(float))
    st = m[fired][[*k, "stop_position_d", "correct_d"]].rename(
        columns={"stop_position_d": "position"}
    )
    st = st.assign(position=st.position.astype(float)).merge(rows, on=[*k, "position"], how="left")
    st["regime"] = st.regime.fillna("not_a_detector_row")
    names_r = ("settled", "stuck", "recovers", "wandering", "other")
    fired_mix = st.regime.value_counts(normalize=True)
    share = st.stratum.dropna().value_counts(normalize=True)
    base_mix = pd.Series(0.0, index=list(names_r))
    for s_, w in share.items():
        r = rows[rows.stratum == s_].regime.value_counts(normalize=True)
        base_mix = base_mix.add(w * r.reindex(names_r, fill_value=0.0), fill_value=0.0)
    out["regime_at_fired_stops"] = {
        "counts": {k_: int(v) for k_, v in st.regime.value_counts().items()},
        "share": {r: float(fired_mix.get(r, 0.0)) for r in names_r},
        "base_share_position_matched": {r: float(base_mix.get(r, 0.0)) for r in names_r},
        "base_share_all_rows": {
            r: float(v) for r, v in rows.regime.value_counts(normalize=True).items()
        },
        "wrong_stops_by_regime": {
            k_: int(v) for k_, v in st[~st.correct_d.astype(bool)].regime.value_counts().items()
        },
    }
    out["note"] = (
        "Fired: the drift arm stopped the trace before the base rule (or the base rule never "
        "stopped early). Unfired traces stop at the same place, so their grade must match."
    )
    return out


def stage_drift(root: Path) -> dict[str, Any]:
    a = root / "analysis"
    f = signal_frame(
        pd.read_parquet(a / "checkpoints.parquet"), pd.read_parquet(a / "traces.parquet")
    )
    return {
        "drift_arm": drift_arm(pd.read_parquet(a / "calibration_traces.parquet"), f, regimes(f))
    }


def stage_signals(root: Path, is_pilot: bool, n_boot: int, seed: int, workers: int) -> dict:
    a = root / "analysis"
    cp = pd.read_parquet(a / "checkpoints.parquet")
    traces = pd.read_parquet(a / "traces.parquet")
    f = signal_frame(cp, traces)
    report: dict[str, Any] = {
        "d1": d1_signals(f, n_boot, seed, workers),
        "self_correction_after_agreeing_wrong": self_correction(f, n_boot, seed),
    }
    report["d3"] = d3_wording(cp, traces, n_boot, seed) if is_pilot else None
    report["d5"], reg = d5_regimes(f, n_boot, seed, workers)
    if is_pilot and (a / "calibration_traces.parquet").exists():
        report["d5"]["pilot_drift_brake"] = d5_pilot_brakes(
            pd.read_parquet(a / "calibration_traces.parquet"), f, reg
        )
    return report


# ---------------------------------------------------------------- stage: gates


def ladder_configs(frozen: BrakeParams) -> list[Config]:
    """The nested rungs. Confidence stays on with lambda 0 (any conf passes), so the rung
    differs from the next one only in the gate added."""
    p = frozen
    return [
        Config("ladder", "k2", replace(p, lambda_c=0.0, reads_think_close=False)),
        Config("ladder", "k3", replace(p, stability_k=3, lambda_c=0.0, reads_think_close=False)),
        Config("ladder", "k2+conf", replace(p, reads_think_close=False)),
        Config("ladder", "k2+conf+tc", p),
    ]


def replay_rows(traces: Sequence[Trace], cfg: Config | None, max_new: int) -> list[dict]:
    """`calibrate.run_config` rows plus the stop answer (raw and normalized)."""
    rows = []
    for tr in traces:
        if cfg is not None and isinstance(cfg.params, EatParams):
            res = replay_eat(tr.meta, tr.records, cfg.params)
        else:
            res = replay(
                tr.meta,
                tr.records,
                None if cfg is None else cfg.params,
                drift_layer=None,
                max_new_tokens=max_new,
                select=SELECTORS[cfg.select] if cfg is not None else is_detector,
            )
        rows.append(
            {
                **{k: tr.meta[k] for k in KEY},
                "stop_reason": res["stop_reason"],
                "early": res["stop_reason"] in EARLY,
                "correct": bool(answer_correct(tr, res)),
                "answer_raw": res["answer"],
                "answer": normalize_answer(res["answer"]),
                "g_reason": res["g_reason"],
                "g_probe": res["g_probe"],
                "g_final": res["g_final"],
                "total_generated": res["total_generated"],
                "stop_position": res.get("stop_position"),
            }
        )
    return rows


_TRACES: list[Trace] = []


def _replay_one(args) -> list[dict]:
    cfg, max_new = args
    return replay_rows(_TRACES, cfg, max_new)


def replay_all(
    traces: list[Trace], configs: Sequence[Config], max_new: int, workers: int
) -> list[list[dict]]:
    global _TRACES
    if workers > 1 and "fork" in mp.get_all_start_methods():
        _TRACES = traces
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            out = list(ex.map(_replay_one, [(c, max_new) for c in configs]))
        _TRACES = []
        return out
    return [replay_rows(traces, c, max_new) for c in configs]


def stop_split(rows: pd.DataFrame, cot: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """D2 statistics of one configuration against CoT on the same traces (same order)."""
    early = rows.early.to_numpy(bool)
    ok = rows.correct.to_numpy(bool)
    cot_ok = cot.correct.to_numpy(bool)
    same = (rows.answer.to_numpy() == cot.answer.to_numpy()) & rows.answer.notna().to_numpy()
    pre = early & ~ok & cot_ok  # pre-empts a correction (the spec-E false brake)
    wfw = early & ~ok & ~cot_ok
    banks = early & ok & ~cot_ok
    rfr = early & ok & cot_ok
    c_tok = cot.total_generated.to_numpy(float)
    gross = (rows.g_reason + rows.g_final).to_numpy(float)
    net = rows.total_generated.to_numpy(float)
    f = early.astype(float)
    stats = {
        "accuracy": wmean(ok.astype(float)),
        "accuracy_minus_cot": wmean(ok.astype(float) - cot_ok.astype(float)),
        "fire_rate": wmean(f),
        "false_brake_rate": wmean(pre.astype(float)),
        "share_pre_empts": wmean(pre.astype(float), early),
        "share_wrong_for_wrong": wmean(wfw.astype(float), early),
        "share_wrong_for_same_wrong": wmean((wfw & same).astype(float), early),
        "share_banks": wmean(banks.astype(float), early),
        "share_right_for_right": wmean(rfr.astype(float), early),
        "pre_empts_per_bank": wratio(pre, banks),
        "self_correction_after_wrong_stop": wratio(pre, pre | wfw),
        "gross_saving": lambda w: 1 - wratio(gross, c_tok)(w),
        "net_saving": lambda w: 1 - wratio(net, c_tok)(w),
    }
    counts = {
        "n": len(rows),
        "early": int(early.sum()),
        "pre_empts": int(pre.sum()),
        "wrong_for_wrong": int(wfw.sum()),
        "wrong_for_same_wrong": int((wfw & same).sum()),
        "banks": int(banks.sum()),
        "right_for_right": int(rfr.sum()),
        "stop_reasons": {k: int(v) for k, v in rows.stop_reason.value_counts().items()},
    }
    return {"counts": counts, **boot_stats(rows.problem_id.to_numpy(), stats, n_boot, seed)}


def wrong_stop_records(
    traces: Sequence[Trace], rows: pd.DataFrame, cot: pd.DataFrame, template: str = TEMPLATE
) -> list[dict[str, Any]]:
    """D4: one record per wrong early stop, for hand labelling.

    `auto_label` is only a suggestion: converged_wrong when the stop answer is CoT's final
    answer, else unconverged_guess. Format artifacts are found by reading `probe_text`."""
    out = []
    for tr, r, c in zip(traces, rows.itertuples(), cot.itertuples(), strict=True):
        if not r.early or r.correct:
            continue
        pos = r.stop_position
        recs = [x for x in tr.records if is_detector(x)]
        at = next((x for x in tr.records if x["position"] == pos), None)
        pr = (at or {}).get("probes", {}).get(template) or {}
        later = [
            x["probes"][template]["normalized"]
            for x in recs
            if x["position"] > pos
            and (x.get("probes") or {}).get(template)
            and x["probes"][template].get("answer") is not None
            and x["probes"][template].get("normalized")
            and not x["probes"][template].get("hedge")
        ]
        text = tr.meta.get("text") or ""
        gen = tr.meta.get("gen_tokens") or 1
        off = int(len(text) * min(1.0, pos / gen))
        out.append(
            {
                **{k: tr.meta[k] for k in KEY},
                "stop_position": int(pos),
                "gen_tokens": int(gen),
                "stop_reason": r.stop_reason,
                "stop_answer": r.answer,
                "cot_final_answer": c.answer,
                "cot_final_correct": bool(c.correct),
                "false_brake": bool(c.correct),
                "conf_geo": pr.get("conf_geo"),
                "think_close": pr.get("think_close"),
                "probe_text": pr.get("generated"),
                "later_probe_answers": later,
                "auto_label": "converged_wrong" if r.answer == c.answer else "unconverged_guess",
                "label": "",
                "context_approx": text[max(0, off - 1500) : off],
            }
        )
    return out


def stop_profiles(rows: pd.DataFrame, cot: pd.DataFrame, f: pd.DataFrame) -> dict[str, Any]:
    """D4: mean signals at the frozen brake's stops, by outcome."""
    stops = rows.assign(cot_correct=cot.correct.to_numpy(bool))[rows.early.to_numpy(bool)]
    m = stops.merge(
        f.rename(columns={"position": "stop_position"}),
        on=[*KEY, "stop_position"],
        how="left",
        suffixes=("", "_cp"),
    )
    kinds = {
        "correct_stop": m.correct.astype(bool),
        "wrong_stop": ~m.correct.astype(bool),
        "false_brake": ~m.correct.astype(bool) & m.cot_correct,
    }
    cols = [s for s in SIGNALS if s in m]
    return {
        k: {"n": int(sel.sum()), **{c: _num(float(m.loc[sel, c].mean())) for c in cols}}
        for k, sel in kinds.items()
    }


def stage_gates(
    cfg, root: Path, pilot_analysis: Path, n_boot: int, seed: int, workers: int, annot: str
) -> tuple[dict, pd.DataFrame, list[dict]]:
    calibration = json.loads((pilot_analysis / "calibration.json").read_text(encoding="utf-8"))
    templates = ("deer", "dynasor") if cfg.run_id == PILOT_RUN else ("deer",)
    base, frozen, _ = frozen_configs(calibration, templates=templates)
    base = [c for c in base if frozen.get(c.method) == c.name]
    ours = next(c for c in base if c.method == BRAKE_CONFIG[0])
    configs = [*ladder_configs(ours.params), *[c for c in base if c.method != BRAKE_CONFIG[0]]]
    max_new = cfg.sampling.max_new_tokens

    traces = load_traces(root, pilot_analysis / "center.npz", LAYER, annot, workers)
    cot = pd.DataFrame(replay_rows(traces, None, max_new))
    per = replay_all(traces, configs, max_new, workers)
    levels = {p.problem_id: p.level for p in load_problems(cfg)}
    ids = sorted(cot.problem_id.unique())
    groups = subsets(cfg.dataset.name, ids, levels)

    report: dict[str, Any] = {"configs": {}, "subsets": {k: len(v) for k, v in groups.items()}}
    frames = [cot.assign(method="cot", config="cot")]
    for c, rows in zip(configs, per, strict=True):
        df = pd.DataFrame(rows)
        frames.append(df.assign(method=c.method, config=c.name))
        res = {}
        for g, pids in groups.items():
            sel = cot.problem_id.isin(pids).to_numpy()
            res[g] = stop_split(
                df[sel].reset_index(drop=True), cot[sel].reset_index(drop=True), n_boot, seed
            )
        report["configs"][f"{c.method}/{c.name}"] = res

    frz = pd.DataFrame(per[LADDER.index("k2+conf+tc")])
    wrong = wrong_stop_records(traces, frz, cot)
    cp_path = root / "analysis" / "checkpoints.parquet"
    if cp_path.exists():
        f = signal_frame(
            pd.read_parquet(cp_path), pd.read_parquet(root / "analysis/traces.parquet")
        )
        report["d4_signal_profiles"] = stop_profiles(frz, cot, f)
    report["d4_wrong_stops"] = {
        "n": len(wrong),
        "auto_label": {
            str(k): int(v)
            for k, v in pd.Series([w["auto_label"] for w in wrong]).value_counts().items()
        },
        "false_brakes": sum(w["false_brake"] for w in wrong),
    }
    report["frozen_brake_is_ladder_top"] = BRAKE_CONFIG[1]
    return report, pd.concat(frames, ignore_index=True), wrong


# ---------------------------------------------------------------- stage: fork


def _valid_probe(p: dict | None) -> str | None:
    if not p or p.get("answer") is None or not p.get("normalized") or p.get("hedge"):
        return None
    return p["normalized"]


def classify_problem(r: dict[str, Any], solvable: bool) -> dict[str, Any]:
    """D6 (a) class of one graded P5 result (`grade_rows` output)."""
    bs = [b for b in r["branches"] if b["stop_reason"] != "pruned"]
    out: dict[str, Any] = {"n_branches": r["n_branches"], "solvable": solvable}
    if r["correct"]:
        return {**out, "class": "correct"}
    if r["n_branches"] <= 1:
        return {**out, "class": "unbranched_wrong"}
    if any(b["correct"] for b in bs):
        return {**out, "class": "vote_loss"}
    root = next(b for b in r["branches"] if b["parent_id"] is None)
    kids = [
        b
        for b in r["branches"]
        if b["parent_id"] == root["branch_id"] and b["fork_checkpoint"] is not None
    ]
    first_kid = min(kids, key=lambda b: b["fork_checkpoint"]) if kids else None
    first = first_kid["fork_checkpoint"] if first_kid else None
    fork_len = first_kid["fork_len"] if first_kid else None
    pre, onset = None, None
    answers = {b["normalized"] for b in bs}
    single = next(iter(answers)) if len(answers) == 1 else None
    for rec in root["checkpoints"]:
        a = _valid_probe(rec.get("probe"))
        if first is not None and rec["checkpoint_idx"] <= first and a is not None:
            pre = a
        if single is not None and onset is None and a == single:
            onset = rec["position"]
    out.update(prefork_answer=pre, final_answers=sorted(a for a in answers if a is not None))
    if len(answers) > 1:
        return {**out, "class": "divergent_failure"}
    if single is None:
        return {**out, "class": "no_answer"}
    if single == pre and solvable:
        frac = onset / fork_len if onset is not None and fork_len else None
        return {**out, "class": "shared_prefix_lockin", "onset_frac_of_prefix": frac}
    why = "unsolvable" if not solvable else "differs_from_prefork"
    return {**out, "class": "shared_wrong_other", "reason": why}


def class_counts(classes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    branched_wrong = [c for c in classes if c["class"] not in ("correct", "unbranched_wrong")]
    n = len(branched_wrong)
    out: dict[str, Any] = {
        "n_results": len(classes),
        "n_branched": sum(c["n_branches"] > 1 for c in classes),
        "n_branched_wrong": n,
    }
    for k in WRONG_CLASSES:
        m = sum(c["class"] == k for c in branched_wrong)
        out[k] = {"n": m, "share": m / n if n else None, "exact_ci": exact_ci(m, n)}
    on = [
        c["onset_frac_of_prefix"]
        for c in branched_wrong
        if c.get("onset_frac_of_prefix") is not None
    ]
    out["lockin_onset_frac_median"] = float(np.median(on)) if on else None
    return out


def per_problem(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("problem_id")[["correct", "total_generated"]].mean().astype(float)


def matched_tokens(
    bob: pd.DataFrame, curve: dict[int, pd.DataFrame], n_boot: int, seed: int
) -> dict[str, Any]:
    """Accuracy of a Majority@N-style curve, interpolated linearly in mean tokens at BoB's
    mean tokens, minus BoB's accuracy. Problems resampled with replacement (pairing by
    problem only)."""
    curve = {n: c for n, c in curve.items() if len(c)}
    ns = sorted(curve)
    if not ns:
        return {"n_problems": 0}
    ids = sorted(set(bob.index).intersection(*[set(curve[n].index) for n in ns]))
    if not ids:
        return {"n_problems": 0}
    b = bob.loc[ids]
    cs = [curve[n].loc[ids] for n in ns]

    def at(w: np.ndarray) -> tuple[float, float, float]:
        sw = w.sum()
        x = np.array([(w * c.total_generated.to_numpy()).sum() / sw for c in cs])
        y = np.array([(w * c.correct.to_numpy()).sum() / sw for c in cs])
        bt = (w * b.total_generated.to_numpy()).sum() / sw
        ba = (w * b.correct.to_numpy()).sum() / sw
        o = np.argsort(x)
        return float(np.interp(bt, x[o], y[o])), ba, bt

    ones = np.ones(len(ids))
    interp, ba, bt = at(ones)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        i, a, _ = at(w)
        diffs.append(i - a)
    xs = [float(c.total_generated.mean()) for c in cs]
    return {
        "n_problems": len(ids),
        "curve": [
            {
                "n": n,
                "accuracy": float(c.correct.mean()),
                "mean_tokens": float(c.total_generated.mean()),
            }
            for n, c in zip(ns, cs, strict=True)
        ],
        "bob_accuracy": ba,
        "bob_mean_tokens": bt,
        "in_range": bool(min(xs) <= bt <= max(xs)),
        "interpolated_accuracy": interp,
        "restart_minus_fork": interp - ba,
        "restart_minus_fork_ci": _interval(diffs),
    }


def weighted_majority_correct(
    answers: Sequence[str | None], correct: Sequence[bool], weights: Sequence[float]
) -> float:
    """Like `p4_replay.majority_correct`, but each ballot counts its weight (B.4 vote).
    Exact weight ties are broken uniformly at random."""
    members: dict[str, list[tuple[float, bool]]] = {}
    for a, ok, w in zip(answers, correct, weights, strict=True):
        if a:
            members.setdefault(a, []).append((float(w), bool(ok)))
    if not members:
        return 0.0
    tot = {a: sum(w for w, _ in v) for a, v in members.items()}
    top = max(tot.values())
    tied = [members[a] for a, t in tot.items() if t >= top - 1e-12]
    return float(np.mean([np.mean([ok for _, ok in v]) for v in tied]))


def weighted_majority_at_n(
    samples: Sequence[dict[str, Any]], ns: Sequence[int], seed: int = 0
) -> dict[int, pd.DataFrame]:
    """`p4_replay.majority_at_n` with each sample's `weight` in the vote."""
    rng = np.random.default_rng(seed)
    by_problem: dict[str, list[dict[str, Any]]] = {}
    for s in sorted(samples, key=lambda s: (s["problem_id"], s["seed"], s["sample_idx"])):
        by_problem.setdefault(s["problem_id"], []).append(s)
    out: dict[int, pd.DataFrame] = {}
    for n in ns:
        recs = []
        for pid, ss in by_problem.items():
            if n > len(ss):
                continue
            ans = [normalize_answer(s.get("extracted")) for s in ss]
            ok = [s.get("correct") is True for s in ss]
            w = [float(s["weight"]) for s in ss]
            k = len(ss)
            if math.comb(k, n) <= MAX_SUBSETS:
                combos: Sequence[Sequence[int]] = list(itertools.combinations(range(k), n))
            else:
                combos = [sorted(rng.choice(k, n, replace=False)) for _ in range(MAX_SUBSETS)]
            acc = np.mean(
                [
                    weighted_majority_correct(
                        [ans[i] for i in c], [ok[i] for i in c], [w[i] for i in c]
                    )
                    for c in combos
                ]
            )
            tok = n * float(np.mean([s["gen_tokens"] for s in ss]))
            recs.append({"problem_id": pid, "correct": float(acc), "total_generated": tok})
        out[n] = pd.DataFrame(recs).set_index("problem_id")
    return out


def stop_group_conf(g: pd.DataFrame, cp: pd.DataFrame) -> pd.Series:
    """Lowest logged group_conf of each replayed trace up to its stop (the whole trace if it
    did not stop early), as BoB's `group_conf` vote weight. 0 when none is logged."""
    k = list(KEY)
    stop = g[[*k, "stop_reason", "stop_position"]].copy()
    stop["upto"] = np.where(stop.stop_reason.isin(EARLY), stop.stop_position.astype(float), np.inf)
    c = cp[[*k, "position", "group_conf"]].merge(stop[[*k, "upto"]], on=k)
    c = c[c.position.astype(float) <= c.upto]
    low = c.groupby(k).group_conf.min()
    w = stop.set_index(k).index.map(low.to_dict()).astype(float)
    return pd.Series(np.nan_to_num(np.asarray(w, float), nan=0.0), index=g.index)


def sample_ns(samples: Sequence[dict[str, Any]]) -> list[int]:
    """1, powers of 2, and k, where k is the smallest per-problem sample count: every N is
    available for every problem. CoT logs hold 16 samples per problem but only 8 (AIME) or
    4 (MATH) were annotated, so Brake-Maj@N stops at the annotated count."""
    counts = pd.Series([s["problem_id"] for s in samples]).value_counts()
    if counts.empty:
        return []
    k = int(counts.min())
    return sorted({1, *[2**i for i in range(1, int(math.log2(k)) + 1)], k})


def _samples(run_id: str, tag: str) -> list[dict[str, Any]]:
    root = run_root(load_registry_entry(run_id), tag)
    return [
        r for d in sorted(root.glob("shard-*")) for r in runinfo.read_jsonl(d / "samples.jsonl")
    ]


def d7_check(classes: dict[str, Any], restart: dict[str, Any]) -> dict[str, Any]:
    allc = classes["all"]
    dominant = max(WRONG_CLASSES, key=lambda k: allc[k]["n"]) if allc["n_branched_wrong"] else None
    beats = {
        k: bool((v.get("restart_minus_fork_ci") or [nan])[0] > 0)
        for k, v in restart.items()
        if v.get("n_problems")
    }
    onset = allc["lockin_onset_frac_median"]
    near_start = bool(onset is not None and onset < NEAR_START)
    go = bool(any(beats.values())) and dominant == "shared_prefix_lockin" and not near_start
    return {
        "restart_beats_fork_ci_above_0": beats,
        "dominant_wrong_class": dominant,
        "lockin_onset_frac_median": onset,
        "errors_start_near_t0": near_start,
        "hint": "consider FREEZE-2 backtracking (design on the 40 pilot L4-5 problems)"
        if go
        else "skip backtracking",
        "note": f"Descriptive hint only. Near t=0 means onset before {NEAR_START:.0%} of the "
        "fork prefix. D7 runs only if restart beats fork and lock-in explains a large share.",
    }


def stage_fork(
    cfg, root: Path, method: str, cot_run: str, tag: str, n_boot: int, seed: int, workers: int
) -> dict[str, Any]:
    problems = load_problems(cfg)
    gold = {p.problem_id: p.gold for p in problems}
    levels = {p.problem_id: p.level for p in problems}
    ids = set(gold)
    rows, _ = load_method(root / method)
    grade_rows(rows, gold, workers)
    samples = [s for s in _samples(cot_run, tag) if s["problem_id"] in ids]
    solvable = {
        pid
        for pid in {s["problem_id"] for s in samples}
        if any(s.get("correct") is True for s in samples if s["problem_id"] == pid)
    }
    classes = [
        classify_problem(r, r["problem_id"] in solvable) | {"problem_id": r["problem_id"]}
        for r in rows
    ]
    groups = subsets(cfg.dataset.name, sorted(ids), levels)
    by = {
        g: class_counts([c for c in classes if c["problem_id"] in pids])
        for g, pids in groups.items()
    }

    bob = per_problem(pd.DataFrame(rows))
    restart = {
        "majority": matched_tokens(bob, majority_at_n(samples, sample_ns(samples)), n_boot, seed)
    }
    gp = run_root(load_registry_entry(cot_run), tag) / "analysis" / GATES_TRACES
    if gp.exists():
        g = pd.read_parquet(gp)
        g = g[(g.config == "k2+conf+tc") & g.problem_id.isin(ids)].reset_index(drop=True)
        cpp = gp.parent / "checkpoints.parquet"
        g["weight"] = (
            stop_group_conf(g, pd.read_parquet(cpp, columns=[*KEY, "position", "group_conf"]))
            if cpp.exists()
            else nan
        )
        braked = [
            {
                **{c: r[c] for c in KEY},
                "extracted": r["answer_raw"],
                "correct": bool(r["correct"]),
                "gen_tokens": float(r["total_generated"]),
                "weight": r["weight"],
            }
            for r in g.to_dict("records")
        ]
        restart["brake_majority"] = matched_tokens(
            bob, majority_at_n(braked, sample_ns(braked)), n_boot, seed
        )
        if g.weight.notna().all():
            restart["brake_majority_group_conf"] = matched_tokens(
                bob, weighted_majority_at_n(braked, sample_ns(braked)), n_boot, seed
            )
            restart["brake_majority_group_conf"]["weight_zero_share"] = float(
                (g.weight == 0).mean()
            )
    else:
        restart["brake_majority"] = {
            "n_problems": 0,
            "missing": f"run the gates stage on {cot_run}",
        }
    return {
        "method": method,
        "cot_run": cot_run,
        "d6a_classes": by,
        "d6a_problems": [c for c in classes if c["class"] not in ("correct", "unbranched_wrong")],
        "d6b_matched_tokens": restart,
        "d7": d7_check(by, restart),
    }


# ---------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["signals", "gates", "drift", "fork"])
    ap.add_argument("--run", required=True, help="P-Gen run (signals, gates) or P5 run (fork)")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--annot", default="annot")
    ap.add_argument("--method", default="bob", help="fork: method directory of the P5 run")
    ap.add_argument("--cot-run", help="fork: CoT log (default by dataset)")
    ap.add_argument("--n-boot", type=int, default=None, help="bootstrap resamples (default 10,000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.run)
    root = run_root(cfg, args.tag)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    n_boot = args.n_boot or 10_000
    if args.stage == "signals":
        report = stage_signals(root, cfg.run_id == PILOT_RUN, n_boot, args.seed, args.workers)
    elif args.stage == "drift":
        report = stage_drift(root)
    elif args.stage == "gates":
        pilot = run_root(load_registry_entry(PILOT_RUN), args.tag) / "analysis"
        report, frame, wrong = stage_gates(
            cfg, root, pilot, n_boot, args.seed, args.workers, args.annot
        )
        frame.to_parquet(out / GATES_TRACES)
        with (out / "review_d4_wrong_stops.jsonl").open("w", encoding="utf-8") as fh:
            for w in wrong:
                fh.write(json.dumps(w, ensure_ascii=False) + "\n")
    else:
        cot_run = args.cot_run or COT_LOGS[cfg.dataset.name]
        report = stage_fork(
            cfg, root, args.method, cot_run, args.tag, n_boot, args.seed, args.workers
        )
    report = {"stage": args.stage, "run": cfg.run_id, "n_boot": n_boot, **report}
    report["git"] = runinfo.git_info()
    report = plain(report)
    runinfo.write_json(out / f"review_{args.stage}.json", report)
    print(f"wrote {out / f'review_{args.stage}.json'}")


if __name__ == "__main__":
    main()
