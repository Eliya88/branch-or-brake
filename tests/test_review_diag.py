"""Review diagnostics D1-D7 on synthetic tables (no torch, no logs)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from bob.analysis.objective2 import _ranks
from bob.analysis.review_diag import (
    LADDER,
    SIGNALS,
    TARGETS,
    boot_stats,
    class_counts,
    classify_problem,
    d1_signals,
    d3_wording,
    d5_regimes,
    drift_arm,
    exact_ci,
    ladder_configs,
    matched_tokens,
    plain,
    regimes,
    sample_ns,
    self_correction,
    signal_frame,
    stop_group_conf,
    stop_split,
    stratified_auroc,
    weighted_majority_at_n,
    weighted_majority_correct,
    wmean,
)
from bob.controller.policy import BrakeParams

KEY = ["problem_id", "seed", "sample_idx"]


def test_stratified_auroc_is_pair_weighted_mean_of_strata():
    rng = np.random.default_rng(0)
    n = 400
    st = rng.integers(0, 3, n)
    y = rng.integers(0, 2, n).astype(float)
    s = np.round(rng.normal(size=n) + y + st, 1)  # strata shift the score: raw AUROC is off
    inv, n_u = _ranks(s)
    got = stratified_auroc(y, inv, n_u, st, 3, np.ones(n))
    num = den = 0.0
    for k in range(3):
        m = st == k
        pairs = y[m].sum() * (1 - y[m]).sum()
        num += roc_auc_score(y[m], s[m]) * pairs
        den += pairs
    assert got == pytest.approx(num / den)


def test_exact_ci_edges():
    assert exact_ci(0, 10)[0] == 0.0
    assert exact_ci(10, 10)[1] == 1.0
    lo, hi = exact_ci(3, 10)
    assert lo < 0.3 < hi
    assert exact_ci(0, 0) is None


def test_boot_stats_point_and_interval():
    g = np.repeat(np.arange(20), 3)
    x = (g % 2).astype(float)
    out = boot_stats(g, {"m": wmean(x)}, 200, 0)["m"]
    assert out["value"] == pytest.approx(0.5)
    assert out["ci"][0] < 0.5 < out["ci"][1]


# ---------------------------------------------------------------- checkpoint frame


def _traces_cp():
    """Four traces of 6 detector checkpoints each (plus checkpoint 0 at position 0).

    t0 settles on the right answer at checkpoint 3. t1 is stuck on "7". t2 is wrong ("5")
    then recovers. t3 has no answer that differs, final correct, and finished=False."""
    seqs = {
        0: ["1", "2", "ans", "ans", "ans", "ans"],
        1: ["3", "7", "7", "7", "7", "7"],
        2: ["5", "5", "5", "ans", "ans", "ans"],
        3: ["4", None, "ans", "6", "ans", "ans"],
    }
    final = {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0}
    rows = []
    for t, seq in seqs.items():
        for i, a in enumerate([None, *seq]):
            later = [x for x in seq[max(i - 1, 0) :] if x is not None]
            y1 = float(a == "ans" and all(x == "ans" for x in later))
            rows.append(
                {
                    "problem_id": f"p{t}",
                    "seed": 0,
                    "sample_idx": 0,
                    "position": 100 * i,
                    "is_detector": True,
                    "trigger": "paragraph",
                    "segment_tokens": 100,
                    "ent_mean": 0.5 - 0.1 * (a == "ans"),
                    "ent_max": 2.0,
                    "ent_p90": 1.0,
                    "ent_last": 0.3,
                    "eat": 0.4,
                    "drift_L18": np.nan if i == 0 else 0.1 * i,
                    "cdrift_L18": np.nan if i == 0 else (0.05 if t == 1 else 0.3),
                    "group_conf": 10.0 + i,
                    "deer_valid": a is not None,
                    "deer_normalized": a,
                    "deer_conf_geo": 0.99 if a == "ans" else (0.6 if a else np.nan),
                    "deer_conf_min": 0.5,
                    "deer_think_close": a == "ans",
                    "deer_correct": (1.0 if a == "ans" else 0.0) if a else np.nan,
                    "y1_deer": y1,
                    "y2_deer": 0.0,
                    "dynasor_valid": a is not None,
                    "dynasor_normalized": a if i % 2 else (a and a + "x"),
                }
            )
    cp = pd.DataFrame(rows)
    traces = pd.DataFrame(
        [
            {
                "problem_id": f"p{t}",
                "seed": 0,
                "sample_idx": 0,
                "level": 5,
                "gen_tokens": 700,
                "finished": t != 3,
                "correct": final[t] if t != 3 else np.nan,
                "forced_correct": final[t] if t == 3 else np.nan,
            }
            for t in seqs
        ]
    )
    return cp, traces


def test_signal_frame_targets():
    cp, traces = _traces_cp()
    f = signal_frame(cp, traces)
    assert len(f) == 4 * 6  # checkpoint 0 dropped
    assert set(SIGNALS) <= set(f.columns) and set(TARGETS) <= set(f.columns)
    t3 = f[f.problem_id == "p3"]
    assert (t3.final_correct == 1).all()  # forced grade used when unfinished
    # Y_benefit is defined only on currently wrong probes, Y_harm only on correct ones.
    assert f.y_benefit.notna().eq(f.y_correct == 0).all()
    assert f.y_harm.notna().eq(f.y_correct == 1).all()
    assert (f[f.problem_id == "p1"].y_benefit == 0).all()
    assert f.stratum.between(0, 9).all()


def test_regimes():
    cp, traces = _traces_cp()
    f = signal_frame(cp, traces)
    reg = regimes(f).groupby(f.problem_id).agg(list)
    assert reg["p0"][-1] == "settled"
    assert reg["p1"][1:] == ["stuck"] * 5
    assert reg["p1"][0] == "wandering"  # "3" is not kept to the end
    assert reg["p2"][:3] == ["recovers"] * 3
    assert reg["p3"][1] == "other"  # invalid probe


def test_signal_stage_pieces_run():
    cp, traces = _traces_cp()
    f = signal_frame(cp, traces)
    d1 = d1_signals(f, 20, 0, workers=1)
    assert set(d1["signals"]) == set(SIGNALS)
    assert d1["signals"]["conf_geo"]["y_correct"]["auroc"] == pytest.approx(1.0)
    sc = self_correction(f, 20, 0)
    # wrong agreed by k >= 2: p1 (stays wrong), p2 (recovers); k >= 3 the same two.
    assert sc["k>=2"]["n_traces"] == 2 and sc["k>=2"]["value"] == pytest.approx(0.5)
    rep, _ = d5_regimes(f, 20, 0, workers=1)
    assert rep["counts"]["stuck"] == 5
    sv = rep["auroc"]["cdrift_L18:regimes"]["stuck_vs_settled"]
    assert sv["auroc"] == pytest.approx(0.0)  # stuck rows drift less
    d3 = d3_wording(cp, traces, 20, 0)
    assert d3["n_both_valid"] == 23
    assert 0 < d3["rates"]["all"]["value"] < 1


# ---------------------------------------------------------------- gates


def test_ladder_rungs_nest():
    frozen = BrakeParams(stability_k=2, lambda_c=0.998, use_drift=False, reads_think_close=True)
    cs = ladder_configs(frozen)
    assert [c.name for c in cs] == list(LADDER)
    k2, k3, conf, top = (c.params for c in cs)
    assert k2.lambda_c == 0.0 and not k2.reads_think_close and k2.use_confidence
    assert k3.stability_k == 3
    assert conf.lambda_c == 0.998 and not conf.reads_think_close
    assert top == frozen


def test_stop_split_counts():
    cot = pd.DataFrame(
        {
            "problem_id": ["a", "b", "c", "d", "e"],
            "correct": [True, False, False, True, False],
            "answer": ["1", "2", "3", "4", "5"],
            "total_generated": [1000] * 5,
        }
    )
    rows = pd.DataFrame(
        {
            "problem_id": ["a", "b", "c", "d", "e"],
            "early": [True, True, True, True, False],
            "correct": [False, False, True, True, False],
            "answer": ["9", "2", "x", "4", "5"],
            "stop_reason": ["brake"] * 4 + ["eos"],
            "g_reason": [400, 400, 400, 400, 1000],
            "g_probe": [100] * 5,
            "g_final": [10, 10, 10, 10, 0],
            "total_generated": [510, 510, 510, 510, 1100],
        }
    )
    out = stop_split(rows, cot, 50, 0)
    c = out["counts"]
    assert (c["pre_empts"], c["wrong_for_wrong"], c["banks"], c["right_for_right"]) == (1, 1, 1, 1)
    assert c["wrong_for_same_wrong"] == 1
    assert out["pre_empts_per_bank"]["value"] == pytest.approx(1.0)
    assert out["false_brake_rate"]["value"] == pytest.approx(0.2)
    assert out["gross_saving"]["value"] == pytest.approx(1 - (4 * 410 + 1000) / 5000)
    assert out["net_saving"]["value"] == pytest.approx(1 - (4 * 510 + 1100) / 5000)


# ---------------------------------------------------------------- fork


def _probe(a):
    return {"answer": f"\\boxed{{{a}}}", "normalized": a, "hedge": False}


def _result(final, correct, prefork="7", n=3):
    root_cps = [
        {"checkpoint_idx": 0, "position": 100, "probe": _probe("3")},
        {"checkpoint_idx": 1, "position": 200, "probe": _probe(prefork)},
        {"checkpoint_idx": 2, "position": 300, "probe": _probe("8")},
    ]
    bs = [
        {
            "branch_id": 0,
            "parent_id": None,
            "fork_checkpoint": None,
            "fork_len": None,
            "stop_reason": "eos",
            "normalized": final[0],
            "correct": correct[0],
            "checkpoints": root_cps,
        }
    ]
    for i in range(1, n):
        bs.append(
            {
                "branch_id": i,
                "parent_id": 0,
                "fork_checkpoint": 1,
                "fork_len": 400,
                "stop_reason": "eos",
                "normalized": final[i],
                "correct": correct[i],
                "checkpoints": [],
            }
        )
    return {"correct": False, "n_branches": n, "branches": bs, "problem_id": "p"}


def test_classify_problem():
    assert classify_problem(_result(["7"] * 3, [False] * 3), True)["class"] == (
        "shared_prefix_lockin"
    )
    lock = classify_problem(_result(["7"] * 3, [False] * 3), True)
    assert lock["onset_frac_of_prefix"] == pytest.approx(200 / 400)
    assert classify_problem(_result(["7"] * 3, [False] * 3), False)["reason"] == "unsolvable"
    assert classify_problem(_result(["8"] * 3, [False] * 3), True)["reason"] == (
        "differs_from_prefork"
    )
    assert classify_problem(_result(["7", "8", "7"], [False] * 3), True)["class"] == (
        "divergent_failure"
    )
    assert classify_problem(_result(["7", "1", "7"], [False, True, False]), True)["class"] == (
        "vote_loss"
    )
    one = _result(["7"], [False], n=1)
    assert classify_problem(one, True)["class"] == "unbranched_wrong"
    counts = class_counts(
        [
            classify_problem(_result(["7"] * 3, [False] * 3), True),
            {"class": "correct", "n_branches": 1},
        ]
    )
    assert counts["n_branched_wrong"] == 1
    assert counts["shared_prefix_lockin"]["n"] == 1


def test_matched_tokens_interpolates_linearly():
    ids = [f"p{i}" for i in range(10)]
    bob = pd.DataFrame({"correct": [0.5] * 10, "total_generated": [3000.0] * 10}, index=ids)
    curve = {
        n: pd.DataFrame(
            {"correct": [0.2 * n] * 10, "total_generated": [1000.0 * n] * 10}, index=ids
        )
        for n in (1, 2, 4)
    }
    out = matched_tokens(bob, curve, 50, 0)
    json.dumps(out)  # no numpy scalars left
    assert out["in_range"]
    assert out["interpolated_accuracy"] == pytest.approx(0.6)  # halfway between N=2 and N=4
    assert out["restart_minus_fork"] == pytest.approx(0.1)


def test_sample_ns_uses_the_smallest_count_and_empty_curves_are_dropped():
    samples = [{"problem_id": p} for p in ["a"] * 8 + ["b"] * 4]
    assert sample_ns(samples) == [1, 2, 4]
    assert sample_ns([]) == []
    bob = pd.DataFrame({"correct": [1.0], "total_generated": [10.0]}, index=["a"])
    empty = pd.DataFrame(columns=["correct", "total_generated"])
    assert matched_tokens(bob, {16: empty}, 10, 0) == {"n_problems": 0}


def test_plain_makes_numpy_json_safe():
    x = {"a": np.bool_(True), "b": [np.float64(0.5), np.int64(3)], 1: np.array([1, 2])}
    assert json.loads(json.dumps(plain(x))) == {"a": True, "b": [0.5, 3], "1": [1, 2]}


def test_weighted_majority_breaks_one_one_ties():
    assert weighted_majority_correct(["1", "2"], [True, False], [1.0, 1.0]) == 0.5
    assert weighted_majority_correct(["1", "2"], [True, False], [2.0, 1.0]) == 1.0
    assert weighted_majority_correct(["1", "2", "2"], [True, False, False], [3, 1, 1]) == 1.0
    assert weighted_majority_correct([None, None], [False, False], [1, 1]) == 0.0
    samples = [
        {
            "problem_id": "p",
            "seed": 0,
            "sample_idx": i,
            "extracted": a,
            "correct": ok,
            "gen_tokens": 10.0,
            "weight": w,
        }
        for i, (a, ok, w) in enumerate([("1", True, 9.0), ("2", False, 1.0), ("2", False, 2.0)])
    ]
    cur = weighted_majority_at_n(samples, [1, 2])
    assert cur[1].correct["p"] == pytest.approx(1 / 3)
    # pairs: (1,2) -> 1, (1,2') -> 1, (2,2') -> 0
    assert cur[2].correct["p"] == pytest.approx(2 / 3)
    assert cur[2].total_generated["p"] == 20.0


def test_stop_group_conf_takes_the_minimum_up_to_the_stop():
    g = pd.DataFrame(
        {
            "problem_id": ["a", "b"],
            "seed": 0,
            "sample_idx": 0,
            "stop_reason": ["brake", "finished"],
            "stop_position": [200.0, None],
        }
    )
    cp = pd.DataFrame(
        {
            "problem_id": ["a"] * 3 + ["b"] * 2,
            "seed": 0,
            "sample_idx": 0,
            "position": [100, 200, 300, 100, 200],
            "group_conf": [9.0, 8.0, 1.0, 5.0, 4.0],
        }
    )
    assert stop_group_conf(g, cp).tolist() == [8.0, 4.0]


def test_drift_arm_counts_fired_stops_and_regimes():
    k = {"seed": 0, "sample_idx": 0}
    cal = pd.DataFrame(
        [
            # drift stops first and is wrong, base right later
            {
                "problem_id": "a",
                **k,
                "config": "K3_l0.995_g128_drift<p25",
                "correct": False,
                "stop_reason": "brake",
                "stop_position": 100.0,
                "total_generated": 100,
            },
            {
                "problem_id": "a",
                **k,
                "config": "det_K3_l0.995_g128",
                "correct": True,
                "stop_reason": "brake",
                "stop_position": 300.0,
                "total_generated": 300,
            },
            # same stop
            {
                "problem_id": "b",
                **k,
                "config": "K3_l0.995_g128_drift<p25",
                "correct": True,
                "stop_reason": "brake",
                "stop_position": 200.0,
                "total_generated": 200,
            },
            {
                "problem_id": "b",
                **k,
                "config": "det_K3_l0.995_g128",
                "correct": True,
                "stop_reason": "brake",
                "stop_position": 200.0,
                "total_generated": 200,
            },
        ]
    )
    f = pd.DataFrame(
        {"problem_id": ["a", "a", "b"], **k, "position": [100, 300, 200], "stratum": [0, 1, 0]}
    )
    reg = pd.Series(["recovers", "settled", "settled"], index=f.index)
    out = drift_arm(cal, f, reg)
    assert out["n_drift_fired"] == 1
    assert out["fired"]["diag_wrong_base_right"] == 1
    assert out["check_unfired_identical"]
    r = out["regime_at_fired_stops"]
    assert r["counts"] == {"recovers": 1}
    # stratum 0 rows: recovers (a@100), settled (b@200)
    assert r["base_share_position_matched"]["recovers"] == pytest.approx(0.5)
    assert out["tokens_saved_where_fired"] == 200.0
