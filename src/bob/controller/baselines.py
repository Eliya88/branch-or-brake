"""Brake baselines that do not fit the probe-stability rule (spec module 7, C.8).

DEER and Dynasor-CoT are `BrakeParams` settings over the same `SignalTracker` (see
`bob.analysis.calibrate`). EAT has its own rule, here: track the entropy after appending
`</think>` (EAT) with an exponential moving mean and variance, and stop once the variance
falls below delta after a warm-up of about 4/alpha evaluations. Re-implemented from the
paper (the EAT repository has no license file). Pure, label-free.

The EAGer-style branch-only baseline (B.4, separate contract) is also here: a sequence
forks when the entropy of the distribution its next token is drawn from is >= theta, until
the problem holds `max_sequences` sequences (EAGer's cap M, reduced to fit memory). The
child draws that token again from its own generator. It never brakes, never prunes and
votes by unweighted majority. EAGer's reallocation of unused budget across problems is
omitted. Re-implemented from the paper (the EAGer repository has no license file).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EatParams:
    alpha: float = 0.1  # EMA timescale 1/alpha
    delta: float = 1e-5  # stop when the EMA variance < delta
    warmup_mult: float = 4.0  # no stop before warmup_mult / alpha evaluations


class EatTracker:
    """Exponential moving mean and variance (West's update) of EAT values."""

    def __init__(self, params: EatParams) -> None:
        self.params = params
        self.n = 0
        self.mean = 0.0
        self.var = 0.0

    @property
    def warmup(self) -> int:
        return math.ceil(self.params.warmup_mult / self.params.alpha)

    def update(self, eat: float) -> bool:
        """Add one EAT value. True when the rule says stop."""
        a = self.params.alpha
        if self.n == 0:
            self.mean, self.var = eat, 0.0
        else:
            d = eat - self.mean
            self.mean += a * d
            self.var = (1 - a) * (self.var + a * d * d)
        self.n += 1
        return self.n >= self.warmup and self.var < self.params.delta


@dataclass(frozen=True)
class EagerParams:
    theta: float = 2.0  # token-entropy threshold (nats), tuned on the pilot (row 6a)
    max_sequences: int = 8  # cap M on sequences per problem, root included

    def __post_init__(self) -> None:
        if self.max_sequences < 1:
            raise ValueError("max_sequences must be >= 1")


def eager_should_fork(token_entropy: float, n_sequences: int, params: EagerParams) -> bool:
    """Fork before sampling this token: high entropy and room under the cap."""
    return token_entropy >= params.theta and n_sequences < params.max_sequences
