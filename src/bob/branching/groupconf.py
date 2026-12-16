"""Streaming DeepConf group confidence for pruning and vote weights (B.4 Prune and Vote).

A branch's token confidences (DeepConf's negative mean top-k log-probability, higher is more
confident) arrive one at a time. `current` is the mean over the last `window` tokens once
that many have arrived, `lowest` is the minimum over every full window so far, which is
DeepConf's lowest group confidence. With fewer than `window` tokens, `lowest` is the mean of
all of them, matching `bob.signals.tokenstats.group_confidence`. A child branch clones its
parent's state, so its windows run over its whole sequence, inherited prefix included.
"""

from __future__ import annotations

import math
from collections import deque


class GroupConfidence:
    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._buf: deque[float] = deque()
        self._sum = 0.0
        self._n = 0
        self._total = 0.0
        self._lowest = math.inf

    def push(self, conf: float) -> None:
        self._buf.append(conf)
        self._sum += conf
        self._total += conf
        self._n += 1
        if len(self._buf) > self.window:
            self._sum -= self._buf.popleft()
        if len(self._buf) == self.window:
            self._lowest = min(self._lowest, self._sum / self.window)

    @property
    def full(self) -> bool:
        return self._n >= self.window

    @property
    def current(self) -> float | None:
        """Mean of the last `window` tokens, None before the first full window."""
        return self._sum / self.window if self.full else None

    @property
    def lowest(self) -> float:
        if self._n == 0:
            return math.nan
        if not self.full:
            return self._total / self._n
        return self._lowest

    def clone(self) -> GroupConfidence:
        new = GroupConfidence(self.window)
        new._buf = deque(self._buf)
        new._sum, new._n, new._total, new._lowest = self._sum, self._n, self._total, self._lowest
        return new
