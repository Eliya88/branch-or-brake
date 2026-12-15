"""Per-token entropy and DeepConf token confidence (spec module 3d, B.4, C.7).

All statistics use the model distribution at temperature 1, over the real vocabulary only:
callers pass logits whose padding rows (index >= 151,665 for R1-Distill) are already -inf
(`Runtime.logits` does this), so untrained rows never move a signal.

DeepConf token confidence is the negative mean log-probability of the top-k tokens
(k = 20 by default, the number of logprobs DeepConf reads). Higher means more confident.
"""

from __future__ import annotations

import torch

DEFAULT_TOP_K = 20


def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy (nats) of softmax(logits) along the last dim. -inf entries count as p = 0."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    return -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1)


def token_stats(
    logits: torch.Tensor, next_ids: torch.Tensor | None = None, top_k: int = DEFAULT_TOP_K
) -> dict[str, torch.Tensor]:
    """Statistics of the distributions in `logits` [..., vocab].

    Returns `entropy`, `conf` (DeepConf token confidence) and, if `next_ids` gives the
    token actually chosen at each position, `logprob` of that token.
    """
    logp = torch.log_softmax(logits.float(), dim=-1)
    p = logp.exp()
    ent = -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1)
    top = torch.topk(logp, top_k, dim=-1).values
    conf = -top.mean(dim=-1)
    out = {"entropy": ent, "conf": conf}
    if next_ids is not None:
        out["logprob"] = logp.gather(-1, next_ids.long().unsqueeze(-1)).squeeze(-1)
    return out


def segment_summary(values, last_w: int = 32) -> dict[str, float]:
    """Mean, max, 90th percentile and mean of the last `last_w` values of one segment."""
    t = torch.as_tensor(values, dtype=torch.float32)
    if t.numel() == 0:
        return {
            "mean": float("nan"),
            "max": float("nan"),
            "p90": float("nan"),
            "last": float("nan"),
        }
    return {
        "mean": float(t.mean()),
        "max": float(t.max()),
        "p90": float(torch.quantile(t, 0.9)),
        "last": float(t[-last_w:].mean()),
    }


def group_confidence(conf, window: int) -> float:
    """DeepConf lowest group confidence: the minimum over sliding windows of the mean token
    confidence. With fewer tokens than `window`, the mean of all tokens."""
    t = torch.as_tensor(conf, dtype=torch.float32)
    if t.numel() == 0:
        return float("nan")
    if t.numel() <= window:
        return float(t.mean())
    sums = torch.nn.functional.avg_pool1d(t[None, None], window, stride=1)
    return float(sums.min())
