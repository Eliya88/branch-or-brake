"""P4 test-log replays: frozen configurations from the pilot calibration and Majority@N."""

from dataclasses import asdict

import pytest

from bob.analysis.branch_sweep_report import BRAKE_CONFIG
from bob.analysis.p4_replay import frozen_configs, majority_at_n, majority_correct, per_problem
from bob.controller.baselines import EatParams
from bob.controller.policy import BrakeParams


def _calibration():
    ours_k1 = BrakeParams(stability_k=1, lambda_c=0.998, use_drift=False, reads_think_close=True)
    ours_k2 = BrakeParams(stability_k=2, lambda_c=0.998, use_drift=False, reads_think_close=True)
    entry = {"select": "detector", "candidate": True, "note": ""}
    return {
        "configs": [
            {"method": "ours", "name": "det+tc_K1_l0.998_g128", "params": asdict(ours_k1), **entry},
            {"method": "ours", "name": BRAKE_CONFIG[1], "params": asdict(ours_k2), **entry},
            {
                "method": "eat",
                "name": "a0.3_d7.2e-03",
                "params": asdict(EatParams(0.3, 7.2e-3)),
                **entry,
            },
        ],
        "chosen": {"ours": {"config": "det+tc_K1_l0.998_g128"}, "eat": {"config": "a0.3_d7.2e-03"}},
    }


def test_frozen_configs_use_the_override_for_ours():
    configs, frozen, skipped = frozen_configs(_calibration())
    assert frozen == {"ours": BRAKE_CONFIG[1], "eat": "a0.3_d7.2e-03"}
    assert isinstance(configs[2].params, EatParams)
    assert configs[1].params.stability_k == 2
    assert skipped == []


def test_frozen_configs_skip_unannotated_wording():
    cal = _calibration()
    q = BrakeParams(stability_k=3, lambda_c=0.0, use_drift=False, template_id="dynasor")
    cal["configs"].append(
        {
            "method": "dynasor",
            "name": "p3_dynasor-wording",
            "params": asdict(q),
            "select": "grid",
            "candidate": False,
            "note": "",
        }
    )
    configs, _, skipped = frozen_configs(cal)
    assert skipped == ["dynasor/p3_dynasor-wording"]
    assert len(configs) == 3
    assert len(frozen_configs(cal, templates=("deer", "dynasor"))[0]) == 4


def test_frozen_configs_skip_drift_on_another_model():
    cal = _calibration()
    p = BrakeParams(stability_k=2, lambda_c=0.998, use_drift=True, reads_think_close=True)
    entry = {"select": "detector", "candidate": False, "note": ""}
    cal["configs"].append({"method": "ours", "name": "drift", "params": asdict(p), **entry})
    assert len(frozen_configs(cal)[0]) == 4
    configs, _, skipped = frozen_configs(cal, drift=False)
    assert skipped == ["ours/drift"]
    assert [c.name for c in configs] == [c["name"] for c in cal["configs"][:3]]


def test_frozen_configs_missing_name_raises():
    cal = _calibration()
    cal["chosen"]["eat"]["config"] = "nope"
    with pytest.raises(ValueError):
        frozen_configs(cal)


def test_majority_correct_ties_and_missing():
    assert majority_correct(["1", "2", "2"], [True, False, False]) == 0.0
    assert majority_correct(["1", "2", "2", "1"], [True, False, False, True]) == 0.5  # 2-2 tie
    assert majority_correct(["1", "2", "3"], [True, False, False]) == pytest.approx(1 / 3)
    assert majority_correct([None, None], [False, False]) == 0.0
    assert majority_correct([None, "3"], [False, True]) == 1.0
    assert majority_correct(["", "", "3"], [False, False, True]) == 1.0  # empty box: no vote


def test_majority_correct_is_order_invariant():
    ans, ok = ["1", "2", "2", "1"], [True, False, False, True]
    assert majority_correct(ans, ok) == majority_correct(ans[::-1], ok[::-1])


def _samples():
    rows = []
    for i, (a, ok, tok) in enumerate(
        [("5", True, 10), ("5", True, 20), ("7", False, 30), ("7", False, 40)]
    ):
        rows.append(
            {
                "problem_id": "p",
                "seed": 0,
                "sample_idx": i,
                "extracted": a,
                "correct": ok,
                "gen_tokens": tok,
            }
        )
    rows.append(
        {
            "problem_id": "q",
            "seed": 0,
            "sample_idx": 0,
            "extracted": None,
            "correct": None,
            "gen_tokens": 5,
        }
    )
    return rows


def test_majority_at_n_exact_expectation():
    m = majority_at_n(_samples(), [1, 2, 4])
    assert m[1].loc["p", "correct"] == pytest.approx(0.5)
    assert m[1].loc["q", "correct"] == 0.0
    # pairs: (0,1) ok, (2,3) wrong, the 4 mixed pairs tie -> 1/2 each: (1 + 0 + 4 / 2) / 6
    assert m[2].loc["p", "correct"] == pytest.approx(0.5)
    assert m[2].loc["p", "total_generated"] == pytest.approx(50)
    assert m[4].loc["p", "correct"] == 0.5  # 2-2 tie
    assert "q" not in m[2].index


def test_per_problem_means():
    t = per_problem(
        [
            {"problem_id": "a", "correct": True, "total_generated": 10},
            {"problem_id": "a", "correct": False, "total_generated": 30},
        ]
    )
    assert t.loc["a", "correct"] == 0.5 and t.loc["a", "total_generated"] == 20
