"""FREEZE-2 rule: agreement stop, cap, tie-break, fallback, and the comparators."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from bob.analysis.branch_grid import BRAKE_PICK
from bob.analysis.calibrate import Trace
from bob.analysis.restart import (
    RESTART_PICK,
    RestartParams,
    Sample,
    analyse,
    braked_sample,
    cot_sample,
    equal_token_bootstrap,
    orders,
    restart,
    restart_table,
)
from bob.signals.probe_result import ProbeResult


def S(answer, correct, tokens, fallback=None):
    return Sample(answer, correct, tokens, fallback)


def test_frozen_values():
    assert dataclasses.asdict(RESTART_PICK) == {"n_max": 4, "agree": 2, "cap": 12_000}
    assert (BRAKE_PICK.stability_k, BRAKE_PICK.lambda_c, BRAKE_PICK.probe_spacing) == (
        2,
        0.998,
        128,
    )
    assert BRAKE_PICK.reads_think_close and not BRAKE_PICK.use_drift


def test_stops_when_two_agree():
    ss = [S("1", False, 100), S("2", True, 200), S("2", True, 300), S("1", False, 400)]
    assert restart(ss) == (True, 600, 3)


def test_tie_goes_to_shortest():
    ss = [S("1", False, 500), S("2", True, 200), S("3", False, 300), S("4", False, 400)]
    assert restart(ss) == (True, 1400, 4)


def test_capped_sample_costs_the_cap_and_does_not_vote():
    ss = [S("1", False, 12_001), S("2", True, 12_000), S("1", False, 20_000), S(None, False, 50)]
    assert restart(ss) == (True, 36_050, 4)


def test_fallback_is_the_first_samples_last_probe():
    cut = [S("9", True, 30_000, fb) for fb in (True, False, False, False)]
    assert restart(cut) == (True, 48_000, 4)
    assert restart([S("9", True, 30_000, None)] * 4) == (False, 48_000, 4)


def test_at_most_n_max_samples():
    assert restart([S(str(i), False, 10) for i in range(9)])[2] == 4


def test_orders():
    assert len(orders(4, 4)) == 24
    assert len(orders(8, 4)) == 1680
    many = orders(16, 4)
    assert len(many) == 2_000 and all(len(set(o)) == 4 for o in many)
    assert many == orders(16, 4)


def test_table_does_not_depend_on_log_order():
    ss = [S("1", False, 500), S("2", True, 200), S("2", True, 300), S("4", False, 13_000)]
    a, b = restart_table({"p": ss}), restart_table({"p": ss[::-1]})
    assert np.allclose(a, b)


def _probe(ans, conf=0.999, close=True):
    p = ProbeResult("deer", "", f"\\boxed{{{ans}}}", ans, conf, conf, False, close, 4, 5, 7)
    return dataclasses.asdict(p)


def _trace(probes, gen=20_000, finished=True, step=5_000):
    recs = [
        {
            "position": step * (i + 1),
            "detected_at": step * (i + 1),
            "is_detector": True,
            "drift": None,
            "probes": {"deer": p},
        }
        for i, p in enumerate(probes)
    ]
    meta = {
        "problem_id": "p",
        "seed": 0,
        "sample_idx": 0,
        "gen_tokens": gen,
        "finished": finished,
        "think_close_pos": gen - 10 if finished else None,
        "text": "so \\boxed{7}" if finished else "...",
        "forced": None,
    }
    labels = {(r["position"], "deer"): r["probes"]["deer"]["normalized"] == "7" for r in recs}
    return Trace(meta, recs, finished, labels)


def test_braked_sample_brakes_and_charges_probes():
    s, res = braked_sample(_trace([_probe("7"), _probe("7")]), 32_768, 12_000)
    assert res["stop_reason"] == "brake"
    assert s == Sample("7", True, 10_010, True)


def test_fallback_ignores_probes_after_the_cap():
    s, _ = braked_sample(_trace([_probe("3"), _probe("4"), _probe("7")]), 32_768, 12_000)
    assert s.tokens > 12_000 and s.correct and s.fallback is False


def test_cut_off_cot_trace_has_no_answer():
    assert cot_sample(_trace([], gen=32_768, finished=False)) == Sample(None, False, 32_768, None)
    assert cot_sample(_trace([])).answer == "7"


def _maj():
    ids = ["a", "b"]
    return {
        n: pd.DataFrame({"correct": acc, "total_generated": [n * 100.0] * 2}, index=ids)
        for n, acc in ((1, [0.0, 0.5]), (2, [0.5, 1.0]))
    }


def test_equal_token_interpolation():
    a = pd.DataFrame({"correct": [1.0, 1.0], "total_generated": [150.0, 150.0]}, index=["a", "b"])
    r = equal_token_bootstrap(a, _maj(), 200)
    assert r["d_accuracy"] == pytest.approx(0.5)
    assert r["equivalent_n"] == pytest.approx(1.5)
    assert r["inside_range"]


def test_analyse_needs_both_parts():
    good = {p: [S("7", True, 60), S("7", True, 60)] for p in ("a", "b")}
    r = analyse(good, good, _maj(), RestartParams(2, 2, 1_000), 200)
    assert r["H4a_vs_brake"]["d_accuracy"] == 0
    assert r["H4b_vs_majority_equal_tokens"]["d_accuracy_ci95"][0] > 0
    assert r["H4_supported"] is False
