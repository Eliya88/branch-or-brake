"""Branch-side pure pieces (no torch): branch rule, cooldown, EAGer fork rule, group
confidence, weighted vote, detector and detokenizer clones."""

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from bob.aggregate.vote import Ballot, vote
from bob.branching.groupconf import GroupConfidence
from bob.controller.baselines import EagerParams, eager_should_fork
from bob.controller.policy import (
    Action,
    BrakeParams,
    BranchParams,
    BudgetState,
    ProbeView,
    SignalState,
    SignalTracker,
    TreeState,
    decide,
)
from bob.runtime.detokenize import IncrementalDetokenizer
from bob.signals.checkpoints import CheckpointDetector, DetectorConfig

BRAKE = BrakeParams(stability_k=2, lambda_c=0.99, use_drift=False)
BRANCH = BranchParams(
    tau_h=1.0, lambda_low=0.9, b_max=3, n_new=2, max_total_branches=6, cooldown=2, r_min=100
)


def state(stability=1, conf=0.5, h=2.0, probed=True, valid=True):
    probe = ProbeView("7" if valid else None, valid, conf, False) if probed else None
    return SignalState(
        position=100,
        detected_at=101,
        probed=probed,
        probe=probe,
        stability=stability,
        drift=None,
        drift_stall=0,
        seg_entropy=h,
    )


def tree(active=1, total=1, since=None):
    return TreeState(active=active, total=total, probes_since_fork=since)


BUDGET = BudgetState(500, 10_000, branch_tokens=500, branch_cap=4_000)


def act(s=None, b=BUDGET, t=None, branch=BRANCH):
    return decide(s or state(), b, BRAKE, branch, t or tree())


def test_branch_fires_when_every_gate_passes():
    d = act()
    assert d.action is Action.BRANCH and d.n == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s": state(h=0.5)},  # entropy below tau_H
        {"s": state(h=math.nan)},  # no segment entropy
        {"s": state(probed=False)},  # decisions only at probed checkpoints
        {"s": state(stability=2, conf=0.95)},  # stable and confident enough, not braked
        {"t": tree(active=3, total=3)},  # B_max concurrent
        {"t": tree(active=1, total=6)},  # max total branches
        {"t": tree(since=1)},  # cooldown not elapsed
        {"b": BudgetState(9_950, 10_000, branch_tokens=500, branch_cap=4_000)},  # problem left
        {"b": BudgetState(500, 10_000, branch_tokens=3_950, branch_cap=4_000)},  # branch left
    ],
)
def test_each_gate_blocks_branching(kwargs):
    assert act(**kwargs).action is Action.CONTINUE


def test_uncertainty_arms_and_child_count():
    assert act(s=state(stability=2, conf=0.85)).action is Action.BRANCH  # conf < lambda_low
    assert act(s=state(stability=0, valid=False, conf=None)).action is Action.BRANCH
    assert act(t=tree(since=2)).action is Action.BRANCH
    assert act(t=tree(active=2, total=2)).n == 1  # bounded by B_max
    assert act(t=tree(active=1, total=5)).n == 1  # bounded by max total


def test_entropy_only_gate_drops_only_the_probe_condition():
    ent = replace(BRANCH, probe_gate=False)
    stable = state(stability=2, conf=0.95)  # stable, confident enough, not braked
    assert act(s=stable).action is Action.CONTINUE
    assert act(s=stable, branch=ent).action is Action.BRANCH
    assert act(s=state(stability=2, conf=0.995), branch=ent).action is Action.BRAKE
    assert act(s=state(stability=2, conf=0.95, h=0.5), branch=ent).action is Action.CONTINUE
    assert act(s=stable, t=tree(since=1), branch=ent).action is Action.CONTINUE


def test_brake_wins_and_brake_only_unchanged():
    confident = state(stability=2, conf=0.995)
    assert act(s=confident).action is Action.BRAKE
    for s in (state(), confident, state(stability=2, conf=0.95)):
        assert decide(s, BUDGET, BRAKE) == decide(s, BUDGET, BRAKE, None, tree())
        assert decide(s, BUDGET, BRAKE).action is not Action.BRANCH


def test_branch_params_validation():
    with pytest.raises(ValueError):
        BranchParams(entropy_stat="median")
    with pytest.raises(ValueError):
        BranchParams(vote_weight="votes")
    with pytest.raises(ValueError):
        BranchParams(b_max=7, max_total_branches=6)


def test_tracker_cooldown_counts_probes_since_fork():
    t = SignalTracker(BRAKE)
    view = ProbeView("7", True, 0.5, False)
    t.update(10, 11, None, view)
    assert t.probes_since_fork is None  # the root never forked: no cooldown
    t.mark_fork()
    child = t.clone()
    t.update(20, 21, None, None)  # an unprobed checkpoint does not count
    t.update(30, 31, None, view)
    assert t.probes_since_fork == 1 and child.probes_since_fork == 0
    assert child.stability == 1 and t.stability == 2  # the clone kept its own history


def test_eager_fork_rule():
    p = EagerParams(theta=2.0, max_sequences=4)
    assert eager_should_fork(2.5, 3, p)
    assert not eager_should_fork(1.5, 3, p)
    assert not eager_should_fork(2.5, 4, p)
    c = EagerParams(theta=2.0, max_sequences=3, max_concurrent=2)
    assert c.max_rows == 2 and p.max_rows == 4
    assert eager_should_fork(2.5, 1, c, n_active=1)
    assert not eager_should_fork(2.5, 2, c, n_active=2)  # two decoding: wait
    assert eager_should_fork(2.5, 2, c, n_active=1)  # one finished: room again
    assert not eager_should_fork(2.5, 3, c, n_active=1)  # three created: done
    with pytest.raises(ValueError):
        EagerParams(max_sequences=3, max_concurrent=4)
    with pytest.raises(ValueError):
        EagerParams(tie_break="probe_conf")


def test_vote_tiebreak_score():
    a, b = Ballot(0, r"\boxed{3}", "3", 1.0, 0.2), Ballot(1, r"\boxed{4}", "4", 1.0, 0.9)
    assert vote([a, b]).normalized == "4"  # tied weight, larger group confidence
    assert vote([Ballot(0, "x", "3", 1.0), Ballot(1, "y", "4", 1.0)]).normalized == "3"
    c = Ballot(2, r"\boxed{3}", "3", 1.0, 0.1)
    assert vote([a, b, c]).normalized == "3"  # weight decides first


def test_group_confidence_matches_brute_force():
    rng = random.Random(0)
    xs = [rng.uniform(0, 5) for _ in range(40)]
    gc = GroupConfidence(7)
    for n, x in enumerate(xs, 1):
        gc.push(x)
        a = np.asarray(xs[:n])
        if n < 7:
            assert gc.current is None and gc.lowest == pytest.approx(a.mean())
        else:
            wins = [a[i : i + 7].mean() for i in range(n - 6)]
            assert gc.current == pytest.approx(wins[-1])
            assert gc.lowest == pytest.approx(min(wins))
    c = gc.clone()
    gc.push(-100.0)
    assert c.lowest != gc.lowest and c.current != gc.current
    assert math.isnan(GroupConfidence(3).lowest)


def test_vote_weighted_tie_and_exclusions():
    v = vote(
        [
            Ballot(0, r"\boxed{3}", "3", 1.0),
            Ballot(1, r"\boxed{4}", "4", 0.8),
            Ballot(2, r"\boxed{4}", "4", 0.7),
            Ballot(3, None, None, 5.0),
            Ballot(4, r"\boxed{9}", "9", 0.0),
        ]
    )
    assert v.normalized == "4" and v.answer == r"\boxed{4}" and v.n_ballots == 3
    assert v.margin == pytest.approx(0.5 / 2.5)
    tie = vote([Ballot(2, r"\boxed{5}", "5", 1.0), Ballot(1, r"\boxed{6}", "6", 1.0)])
    assert tie.normalized == "6" and tie.margin == 0.0  # lowest branch id wins a tie
    assert vote([]).answer is None and vote([]).margin == 0.0
    assert vote([Ballot(0, r"\boxed{1}", "1", 0.3)]).margin == 1.0


def test_detector_clone_is_independent():
    pieces = ["word "] * 40 + ["\n\n"] + ["more "] * 40 + [" Wait"] + [","] + ["x "] * 40
    cfg = DetectorConfig(min_segment=8, interval=24)
    whole = CheckpointDetector(cfg)
    expected = [cp for p in pieces for cp in whole.push(p)]
    a = CheckpointDetector(cfg)
    got = [cp for p in pieces[:45] for cp in a.push(p)]
    b = a.clone()
    for p in ["junk "] * 30:
        a.push(p)
    got += [cp for p in pieces[45:] for cp in b.push(p)]
    assert got == expected
    assert b.text == whole.text and a.text != whole.text


class CharTokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


def test_detokenizer_clone_is_independent():
    d = IncrementalDetokenizer(CharTokenizer())
    for i in b"abc":
        d.push(i)
    c = d.clone()
    assert d.push(ord("x")) == "x"
    assert c.push(ord("y")) == "y"
    assert c._ids == [97, 98, 99, 121] and d._ids == [97, 98, 99, 120]
