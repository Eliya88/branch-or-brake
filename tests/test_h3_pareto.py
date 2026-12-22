"""H3 dominance: definition, operating points, frontier."""

import pandas as pd
import pytest

from bob.analysis.h3_pareto import dominates, frontier, h3, online_tables, replay_points


def _table(correct, tokens):
    ids = [f"p{i}" for i in range(len(correct))]
    return pd.DataFrame({"correct": correct, "total_generated": tokens}, index=ids)


def test_dominates_needs_one_strict():
    b = (0.5, 100)
    assert dominates((0.5, 99), b) and dominates((0.6, 100), b)
    assert not dominates(b, b)
    assert not dominates((0.6, 101), b) and not dominates((0.4, 10), b)


def test_h3_lists_dominating_points_only():
    bob = _table([1.0, 0.0], [100, 100])
    points = {
        "same": _table([1.0, 0.0], [100, 100]),
        "cheaper": _table([0.0, 1.0], [50, 50]),
        "less accurate": _table([0.0, 0.0], [10, 10]),
        "Majority@2": (0.9, 80.0),
    }
    r = h3(bob, points, n_resamples=100)
    assert [x["point"] for x in r["dominating"]] == ["Majority@2", "cheaper"]
    assert r["n_points"] == 4 and r["n_dominating"] == 2 and not r["supported"]
    assert "bootstrap" not in r["dominating"][0]
    assert r["dominating"][1]["bootstrap"]["d_tokens_rel"] == pytest.approx(-0.5)
    assert h3(bob, {"same": points["same"]}, 100)["supported"]


def test_frontier_drops_dominated_points():
    pts = {"a": (0.5, 10.0), "b": (0.4, 20.0), "c": (0.7, 30.0), "d": (0.6, 10.0)}
    assert [p["point"] for p in frontier(pts)] == ["d", "c"]


def test_replay_points_average_per_problem_and_mark_frozen():
    tr = pd.DataFrame(
        {
            "method": ["ours"] * 3 + ["cot"],
            "config": ["x"] * 3 + ["cot"],
            "problem_id": ["a", "a", "b", "a"],
            "correct": [True, False, True, True],
            "total_generated": [10, 30, 40, 100],
        }
    )
    maj = {"2": {"accuracy": 0.9, "mean_total_generated": 200.0}}
    p = replay_points(tr, {"frozen": {"ours": "x"}, "majority_at_n": maj})
    assert set(p) == {"replay ours x (frozen)", "replay cot cot", "Majority@2"}
    t = p["replay ours x (frozen)"]
    assert t.loc["a", "correct"] == 0.5 and t.total_generated.mean() == 30


def _run(ids, methods):
    return pd.DataFrame(
        [
            {"problem_id": i, "method": m, "correct": 1.0, "total_generated": 5, "n_samples": 1}
            for i in ids
            for m in methods
        ]
    )


def test_online_tables_need_the_method_in_every_run():
    t = online_tables([_run(["a"], ["bob", "cot"]), _run(["b"], ["bob", "brake", "cot"])])
    assert set(t) == {"bob"} and sorted(t["bob"].index) == ["a", "b"]
