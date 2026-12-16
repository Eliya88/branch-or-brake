"""Brake baselines that do not fit the probe-stability rule (spec module 7, C.8).

DEER and Dynasor-CoT are `BrakeParams` settings over the same `SignalTracker` (see
`bob.analysis.calibrate`). EAT has its own rule, here: track the entropy after appending
`</think>` (EAT) with an exponential moving mean and variance, and stop once the variance
falls below delta after a warm-up of about 4/alpha evaluations. Re-implemented from the
paper (the EAT repository has no license file). Pure, label-free.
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
