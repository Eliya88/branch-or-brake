"""Overthinking bounds and outcome efficiency."""

import numpy as np
import pandas as pd
import pytest

from bob.analysis.overthinking import add_brake, first_correct, report, summarize, trace_table


def test_first_correct_bounds():
    r = first_correct([10, 20, 30, 40], [False, True, False, True], True, 100)
    assert (r["first_early"], r["first_late"]) == (10, 20)
    assert (r["settled_early"], r["settled_late"]) == (30, 40)


def test_first_correct_edge_cases():
    r = first_correct([10, 20], [True, True], True, 100)  # at the first probe
    assert (r["first_early"], r["first_late"], r["settled_late"]) == (0, 10, 10)
    r = first_correct([10, 20], [False, False], True, 100)  # only the final answer
    assert (r["first_early"], r["first_late"]) == (20, 100)
    r = first_correct([10, 20], [False, False], False, 100)  # never
    assert np.isnan(r["first_late"]) and np.isnan(r["settled_early"])
    r = first_correct([10, 20], [True, True], False, 100)  # overthinking to a wrong answer
    assert r["first_late"] == 10 and np.isnan(r["settled_late"])
    r = first_correct([], [], True, 100)  # no probes
    assert (r["first_early"], r["first_late"]) == (0, 100)


def _frames():
    cp = pd.DataFrame(
        {
            "problem_id": ["a", "a", "b"],
            "seed": 0,
            "sample_idx": 0,
            "position": [20, 10, 50],
            "deer_correct": [1.0, 1.0, 0.0],
            "deer_valid": [True, False, True],  # an invalid probe never counts
        }
    )
    tr = pd.DataFrame(
        {
            "problem_id": ["a", "b"],
            "seed": 0,
            "sample_idx": 0,
            "level": [1, 5],
            "gen_tokens": [100, 200],
            "finished": [True, False],
            "correct": [1.0, 1.0],  # b is truncated: its forced answer decides
            "forced_correct": [np.nan, 0.0],
        }
    )
    return cp, tr


def test_trace_table_and_summary():
    t = trace_table(*_frames())
    assert t.final_correct.tolist() == [True, False]
    assert t.first_late[0] == 20 and t.first_early[0] == 10 and np.isnan(t.first_late[1])
    replay = pd.DataFrame(
        {
            "method": "ours",
            "config": "det+tc_K2_l0.998_g128",
            "problem_id": ["a", "b"],
            "seed": 0,
            "sample_idx": 0,
            "g_reason": [60, 200],
            "g_final": [0, 0],
        }
    )
    s = summarize(add_brake(t, replay), n_boot=50)["stats"]
    v = {k: x["value"] for k, x in s.items()}
    assert v["first/reached_rate"] == 0.5
    assert v["first/late/overthinking_tokens"] == 40  # (80 + 0) / 2
    assert v["first/early/overthinking_tokens_if_reached"] == 90
    assert v["first/late/overthinking_share"] == pytest.approx(80 / 300)
    assert v["first/late/outcome_efficiency"] == pytest.approx(0.1)  # (0.2 + 0) / 2
    assert v["first/late/overthinking_removed_by_brake"] == pytest.approx(0.5)  # 80 -> 40
    with pytest.raises(ValueError):
        add_brake(t, replay.iloc[:1])


def test_report_groups_by_level():
    r = report(trace_table(*_frames()), "math500", n_boot=20)
    assert set(r) == {"all", "L1", "L5"}
    assert r["L5"]["stats"]["first/late/outcome_efficiency"]["value"] == 0
