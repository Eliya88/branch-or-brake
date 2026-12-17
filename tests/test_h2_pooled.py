"""H2 pooling over benchmarks and seeds."""

import pandas as pd
import pytest

from bob.analysis.h2_pooled import h2_tests, pool_runs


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
    assert "bob-eager" not in out["pooled"]
