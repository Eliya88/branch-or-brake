"""Numpy branch statistics shared by the online loop and the label-free pilot analysis.

`segment_stat` is the segment entropy statistic the branch rule reads (B.4), with the same
definitions as `bob.signals.tokenstats.segment_summary`. `lowest_group_conf` is DeepConf's
lowest group confidence over a whole sequence, the offline twin of
`bob.branching.groupconf.GroupConfidence.lowest`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def segment_stat(values: Sequence[float] | np.ndarray, stat: str, last_w: int = 32) -> float:
    """One statistic of a segment's token entropies: mean, max, p90 or last (mean of the
    last `last_w`). NaN for an empty segment."""
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return math.nan
    if stat == "mean":
        return float(a.mean())
    if stat == "max":
        return float(a.max())
    if stat == "p90":
        return float(np.quantile(a, 0.9))
    if stat == "last":
        return float(a[-last_w:].mean())
    raise ValueError(f"unknown entropy statistic {stat!r}")


def lowest_group_conf(conf: Sequence[float] | np.ndarray, window: int) -> float:
    """Minimum over full sliding windows of the mean token confidence. With fewer than
    `window` tokens, the mean of all of them. NaN when empty."""
    if window < 1:
        raise ValueError("window must be >= 1")
    a = np.asarray(conf, dtype=np.float64)
    if a.size == 0:
        return math.nan
    if a.size < window:
        return float(a.mean())
    c = np.concatenate([[0.0], np.cumsum(a)])
    return float(((c[window:] - c[:-window]) / window).min())
