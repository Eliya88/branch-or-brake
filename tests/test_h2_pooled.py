"""H2 pooling over benchmarks and seeds."""

import pandas as pd
import pytest

from bob.analysis.h2_pooled import check_overlap, h2_tests, pool_cot, pool_runs


def _frame(method, ids, correct, tokens, n):
    return pd.DataFrame(
        {
            "problem_id": ids,
            "correct": correct,
            "total_generated": tokens,
            "n_samples": n,
            "method": method,
        }
    )


def test_pool_runs_merges_seeds_and_keys_by_dataset():
    s1 = pd.concat(
        [_frame("bob", ["p"], [1.0], [100], [1]), _frame("brake", ["p"], [0.0], [50], [1])]
    )
    s2 = pd.concat(
        [_frame("bob", ["p"], [0.0], [300], [3]), _frame("brake", ["p"], [1.0], [70], [3])]
    )
    aime = pd.concat(
        [_frame("bob", ["p"], [1.0], [900], [1]), _frame("brake", ["p"], [1.0], [800], [1])]
    )
    t = pool_runs([("math500", s1), ("math500", s2), ("aime", aime)])
    assert set(t) == {"bob", "brake"}
    assert set(t["bob"].index) == {"math500/p", "aime/p"}  # same id, different benchmark
    assert t["bob"].loc["math500/p", "correct"] == pytest.approx(0.25)  # (1 + 0 * 3) / 4
    assert t["bob"].loc["math500/p", "total_generated"] == pytest.approx(250)
    assert t["bob"].loc["math500/p", "n_samples"] == 4


def test_h2_tests_pooled_and_per_benchmark():
    ids = ["math500/a", "math500/b", "aime/c"]
    bob = pd.DataFrame({"correct": [1.0, 1.0, 0.0], "total_generated": [2, 2, 2]}, index=ids)
    brake = pd.DataFrame({"correct": [0.0, 1.0, 0.0], "total_generated": [1, 1, 1]}, index=ids)
    out = h2_tests({"bob": bob, "brake": brake}, n_resamples=200)
    assert set(out) == {"pooled", "aime", "math500"}
    assert out["pooled"]["bob-brake"]["n_problems"] == 3
    assert out["pooled"]["bob-brake"]["d_accuracy"] == pytest.approx(1 / 3)
    assert out["math500"]["bob-brake"]["d_accuracy"] == pytest.approx(0.5)
    assert out["aime"]["bob-brake"]["d_accuracy"] == 0
    assert "bob-eager" not in out["pooled"] and "vs_cot" not in out["pooled"]


def test_check_overlap():
    a = ("math13", "math500", [1], {"p1", "p2"})
    b = ("math45", "math500", [1], {"p3"})
    check_overlap([a, b])  # same seed, disjoint problems: fine (L1-3 + L4-5)
    check_overlap([a, ("aime", "aime", [1], {"p1"})])  # other benchmark
    check_overlap([a, ("math13-s2", "math500", [2], {"p1", "p2"})])  # other seed
    with pytest.raises(ValueError):
        check_overlap([a, a])
    with pytest.raises(ValueError):
        check_overlap([a, ("x", "math500", [1, 2], {"p2"})])


def test_pool_cot_once_and_vs_cot():
    c1 = _frame("cot", ["a", "b"], [1.0, 0.0], [100, 100], [8, 8])
    c2 = _frame("cot", ["a", "b"], [1.0, 0.0], [100, 100], [8, 8])  # second seed's run
    cot = pool_cot([("math500", c1), ("math500", c2)])
    assert list(cot.index) == ["math500/a", "math500/b"] and cot.n_samples.tolist() == [8, 8]
    bob = pd.DataFrame({"correct": [1.0, 0.0], "total_generated": [50, 50]}, index=cot.index)
    out = h2_tests({"bob": bob}, n_resamples=200, cot=cot)
    r = out["math500"]["vs_cot"]["bob"]
    assert r["d_tokens_rel"] == pytest.approx(-0.5) and r["h1_flags"]["tokens_cut_ge_25pct"]
