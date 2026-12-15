"""Hidden-state drift between consecutive segments (spec module 3a, B.4, B.5).

A segment's representation is the mean hidden state of its tokens at one layer. Drift at
checkpoint k is 1 - cos(mean(seg_k), mean(seg_k-1)), optionally after subtracting a
centering vector estimated on the pilot (anisotropy compresses raw cosines).

Annotation stores per-segment sums at the finest checkpoint granularity (detector
boundaries plus the 128-token grid), so any coarser segmentation can be rebuilt exactly
by adding sums and token counts (`merge_segments`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def drift(a: np.ndarray, b: np.ndarray, center: np.ndarray | None = None) -> float:
    """1 - cosine similarity of two segment means, after subtracting `center` if given."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if center is not None:
        a = a - center
        b = b - center
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(1.0 - np.dot(a, b) / (na * nb))


def merge_segments(
    sums: np.ndarray, counts: Sequence[int], bounds: Sequence[int], fine_bounds: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Re-segment finest-level sums into coarser segments.

    `sums` [n_fine, ...] are per-fine-segment sums, `counts` their token counts and
    `fine_bounds` their end positions (strictly increasing). `bounds` are the coarse end
    positions, each of which must be one of `fine_bounds`. Returns (coarse sums, counts).
    """
    index = {b: i for i, b in enumerate(fine_bounds)}
    out_sums, out_counts = [], []
    start = 0
    for b in bounds:
        if b not in index:
            raise ValueError(f"coarse boundary {b} is not a fine boundary")
        stop = index[b] + 1
        out_sums.append(np.asarray(sums[start:stop]).sum(axis=0))
        out_counts.append(int(np.sum(counts[start:stop])))
        start = stop
    return np.stack(out_sums) if out_sums else np.zeros((0,) + sums.shape[1:]), np.array(out_counts)


def drifts_from_sums(
    sums: np.ndarray, counts: Sequence[int], center: np.ndarray | None = None
) -> list[float]:
    """Drift at each segment from its sum and token count. The first segment has none (nan)."""
    means = [s / max(c, 1) for s, c in zip(sums, counts, strict=True)]
    out = [float("nan")]
    for k in range(1, len(means)):
        out.append(drift(means[k], means[k - 1], center))
    return out
