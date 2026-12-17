"""Weighted vote over terminal branches (spec module 6, B.4 Vote).

answer = argmax over normalized answers of the summed branch weights. Ballots without a
normalized answer do not vote. A tie goes to the answer whose lowest supporting branch id
is smallest (the root's answer wins a tie it is part of), so the result does not depend on
the order branches finished in. Ballots may carry a `tiebreak` score (EAGer-style with
`tie_break="group_conf"`): tied answers are then ordered by the summed score of their
supporters first, and by branch id after that. The margin is (top - runner-up) / total weight, 1.0 with a
single answer and 0.0 with no ballots.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ballot:
    branch_id: int
    answer: str | None  # the re-wrapped `\boxed{...}` answer
    normalized: str | None
    weight: float
    tiebreak: float = 0.0


@dataclass(frozen=True)
class VoteResult:
    answer: str | None
    normalized: str | None
    margin: float
    n_ballots: int
    weights: dict[str, float] = field(default_factory=dict)


def vote(ballots: Sequence[Ballot]) -> VoteResult:
    valid = [b for b in ballots if b.normalized is not None and b.weight > 0]
    if not valid:
        return VoteResult(None, None, 0.0, 0)
    weights: dict[str, float] = {}
    second: dict[str, float] = {}
    first: dict[str, Ballot] = {}
    for b in sorted(valid, key=lambda b: b.branch_id):
        weights[b.normalized] = weights.get(b.normalized, 0.0) + b.weight
        second[b.normalized] = second.get(b.normalized, 0.0) + b.tiebreak
        first.setdefault(b.normalized, b)
    order = sorted(weights, key=lambda a: (-weights[a], -second[a], first[a].branch_id))
    top = order[0]
    total = sum(weights.values())
    runner = weights[order[1]] if len(order) > 1 else 0.0
    return VoteResult(
        answer=first[top].answer,
        normalized=top,
        margin=(weights[top] - runner) / total,
        n_ballots=len(valid),
        weights=weights,
    )
