"""Within-tree and counterfactual branch recovery."""

import pytest

from bob.analysis.recovery import recovery, within_tree


def _res(pid, correct, branches):
    """branches: (stop_reason, correct), the first is the root."""
    bs = [
        {"branch_id": i, "parent_id": None if i == 0 else 0, "stop_reason": s, "correct": c}
        for i, (s, c) in enumerate(branches)
    ]
    return {
        "problem_id": pid,
        "seed": 1,
        "sample_idx": 0,
        "correct": correct,
        "n_branches": len(bs),
        "branches": bs,
    }


def test_within_tree_classes():
    assert within_tree(_res("a", True, [("brake", True)])) is None
    assert within_tree(_res("a", True, [("eos", False), ("brake", True)])) == "recovered"
    pruned = _res("a", True, [("pruned", False), ("brake", True)])
    assert within_tree(pruned) == "recovered_root_pruned"
    assert within_tree(_res("a", False, [("eos", True), ("brake", False)])) == "lost_in_vote"
    assert within_tree(_res("a", True, [("eos", True), ("brake", False)])) is None
    assert within_tree(_res("a", False, [("eos", False), ("brake", True)])) is None


def test_recovery_counts_and_noise_split():
    rows = [
        _res("a", True, [("eos", False), ("brake", True)]),  # won, within tree
        _res("b", True, [("brake", True)]),  # won without branching: noise
        _res("c", False, [("eos", True), ("brake", False)]),  # lost in the vote
        _res("d", True, [("pruned", False), ("brake", True)]),  # brake-only solves it too
    ]
    brake = [
        _res("a", False, [("brake", False)]),
        _res("b", False, [("brake", False)]),
        _res("c", True, [("brake", True)]),
        _res("d", True, [("brake", True)]),
    ]
    r = recovery(rows, brake)
    w, c = r["within_tree"], r["counterfactual"]
    assert (w["recovered"], w["root_pruned"], w["lost_in_vote"]) == (2, 1, 1)
    assert w["of_branched"]["rate"] == pytest.approx(2 / 3)
    assert (c["all"]["won"], c["all"]["lost"]) == (2, 1)
    assert (c["branched"]["won"], c["unbranched"]["won"]) == (1, 1)
    assert c["recovery_rate"]["rate"] == 1.0 and c["won_and_within_tree"] == 1


def test_recovery_without_a_brake_run():
    assert recovery([_res("a", True, [("brake", True)])], [])["counterfactual"] is None
