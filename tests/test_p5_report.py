"""P5 report: CoT and method tables, the paired bootstrap, subsets and comparisons."""

import numpy as np
import pandas as pd
import pytest

from bob.analysis.p5_report import (
    COT_LOGS,
    compare,
    cot_table,
    h1_flags,
    method_table,
    paired_bootstrap,
    subsets,
)
from bob.orchestration.registry import load_registry_entry


def _cot_samples():
    return [
        {"problem_id": "2024-I-1", "correct": True, "gen_tokens": 100, "truncated": False},
        {"problem_id": "2024-I-1", "correct": None, "gen_tokens": 300, "truncated": True},
        {"problem_id": "2025-I-1", "correct": False, "gen_tokens": 50, "truncated": False},
        {"problem_id": "other", "correct": True, "gen_tokens": 7, "truncated": False},
    ]


def test_cot_table_counts_ungraded_as_wrong_and_filters():
    t = cot_table(_cot_samples(), {"2024-I-1", "2025-I-1"})
    assert set(t.index) == {"2024-I-1", "2025-I-1"}
    assert t.loc["2024-I-1", "correct"] == 0.5
    assert t.loc["2024-I-1", "total_generated"] == 200
    assert t.loc["2024-I-1", "truncated"] == 0.5
    assert t.loc["2024-I-1", "n_samples"] == 2


def test_method_table_averages_over_seeds():
    rows = [
        {"problem_id": "a", "correct": True, "total_generated": 10, "n_branches": 1},
        {"problem_id": "a", "correct": False, "total_generated": 30, "n_branches": 3},
        {"problem_id": "b", "correct": True, "total_generated": 5, "n_branches": 1},
    ]
    t = method_table(rows)
    assert t.loc["a", "correct"] == 0.5
    assert t.loc["a", "total_generated"] == 20
    assert t.loc["a", "n_branches"] == 2
    assert t.loc["b", "n_samples"] == 1


def _table(acc, tok, ids=None):
    ids = ids or [f"p{i}" for i in range(len(acc))]
    return pd.DataFrame(
        {"correct": acc, "total_generated": tok}, index=pd.Index(ids, name="problem_id")
    )


def test_paired_bootstrap_identical_is_zero():
    rng = np.random.default_rng(1)
    t = _table(rng.integers(0, 2, 50).astype(float), rng.integers(100, 1000, 50))
    r = paired_bootstrap(t, t, n_resamples=500)
    assert r["n_problems"] == 50
    assert r["d_accuracy"] == 0 and r["d_accuracy_ci95"] == [0.0, 0.0]
    assert r["p_one_sided"] == 1.0
    assert r["d_tokens_rel"] == pytest.approx(0.0)


def test_paired_bootstrap_better_and_cheaper():
    n = 60
    a = _table(np.ones(n), np.full(n, 50.0))
    b = _table(np.r_[np.ones(n // 2), np.zeros(n // 2)], np.full(n, 100.0))
    r = paired_bootstrap(a, b, n_resamples=2000)
    assert r["d_accuracy"] == pytest.approx(0.5)
    assert r["d_accuracy_ci95"][0] > 0.3
    assert r["p_one_sided"] == 0.0
    assert r["d_tokens_rel"] == pytest.approx(-0.5)
    assert h1_flags(r) == {"tokens_cut_ge_25pct": True, "d_accuracy_ci_low_ge_minus_2pp": True}


def test_paired_bootstrap_uses_shared_problems_only():
    a = _table([1.0, 1.0], [10, 10], ["x", "y"])
    b = _table([0.0, 1.0], [10, 20], ["y", "z"])
    r = paired_bootstrap(a, b, n_resamples=100)
    assert r["n_problems"] == 1
    assert r["d_accuracy"] == 1.0
    assert paired_bootstrap(a, _table([1.0], [1], ["q"]))["n_problems"] == 0
    assert h1_flags({"n_problems": 0}) is None


def test_subsets_by_aime_year():
    ids = ["2024-I-1", "2024-II-3", "2025-I-2"]
    s = subsets("aime", ids)
    assert s["all"] == set(ids)
    assert s["2024"] == {"2024-I-1", "2024-II-3"} and s["2025"] == {"2025-I-2"}
    assert set(subsets("math500", ["a"])) == {"all"}


def test_subsets_by_math_level():
    levels = {"a": 1, "b": 3, "c": 4, "d": 5, "e": 5}
    s = subsets("math500", list(levels), levels)
    assert set(s) == {"all", "L1", "L3", "L4", "L5", "L1-3", "L4-5"}
    assert s["L5"] == {"d", "e"} and s["L4-5"] == {"c", "d", "e"} and s["L1-3"] == {"a", "b"}
    # an L4-5 run: per level, but no band equal to `all`
    s45 = subsets("math500", ["c", "d", "e"], levels)
    assert set(s45) == {"all", "L4", "L5"}
    assert set(subsets("math500", ["d", "e"], levels)) == {"all"}  # one level only


def test_compare_pairs_present_methods_only():
    ids = ["2024-I-1", "2025-I-1"]
    cot = _table([0.5, 0.25], [1000, 2000], ids)
    tables = {
        "bob": _table([1.0, 0.0], [500, 900], ids),
        "brake": _table([1.0, 0.0], [400, 800], ids),
    }
    out = compare(tables, cot, subsets("aime", ids), n_resamples=200)
    assert set(out) == {"all", "2024", "2025"}
    assert set(out["all"]["vs_cot"]) == {"bob", "brake"}
    assert set(out["all"]["pairs"]) == {"bob-brake"}
    assert out["2024"]["vs_cot"]["bob"]["d_accuracy"] == pytest.approx(0.5)
    assert out["all"]["pairs"]["bob-brake"]["d_accuracy"] == 0


def test_compare_bob_vs_entropy_gate():
    ids = ["a", "b"]
    cot = _table([0.5, 0.5], [1000, 1000], ids)
    tables = {
        "bob": _table([1.0, 1.0], [600, 600], ids),
        "bob_entropy": _table([1.0, 0.0], [900, 900], ids),
    }
    pairs = compare(tables, cot, {"all": set(ids)}, n_resamples=200)["all"]["pairs"]
    assert set(pairs) == {"bob-bob_entropy"}
    assert pairs["bob-bob_entropy"]["d_accuracy"] == pytest.approx(0.5)
    assert pairs["bob-bob_entropy"]["d_tokens_rel"] == pytest.approx(600 / 900 - 1)


def test_cot_logs_match_benchmarks():
    for dataset, run_id in COT_LOGS.items():
        cfg = load_registry_entry(run_id)
        assert cfg.dataset.name == dataset and cfg.method == "cot"
    for run_id in ("p5-aime-s1", "p5-math45-s1"):
        p5 = load_registry_entry(run_id)
        cot = load_registry_entry(COT_LOGS[p5.dataset.name])
        assert p5.sampling.max_new_tokens == cot.sampling.max_new_tokens
        assert p5.prompt_template_id == cot.prompt_template_id
        assert p5.model == cot.model
        assert (p5.sampling.temperature, p5.sampling.top_p) == (
            cot.sampling.temperature,
            cot.sampling.top_p,
        )
        assert p5.sampling.seeds != cot.sampling.seeds  # online seeds differ from the logs
