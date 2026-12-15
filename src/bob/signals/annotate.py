"""White-box annotation of a finished trace (spec path P-Annot, B.1, B.5, P2).

Given the prompt and generated token ids of one trace, the annotator

1. runs the checkpoint detector over the generated text (the same detector the online
   loop uses) and adds a fixed grid every `grid` tokens, so both our policy and Dynasor
   can be replayed (B.4),
2. teacher-forces the whole sequence once, in chunks, recording per-token entropy, DeepConf
   token confidence and the log-probability of each generated token, plus per-segment sums
   of the hidden states at every candidate layer (finest segmentation = detector
   boundaries plus grid),
3. runs the answer probe (and the EAT probe) at every logged position, in micro-batches
   whose cached tokens stay under the GPU-wide cap (C.1),
4. for a trace that did not finish (no EOS), runs the forced-answer probe at its end, so
   replay can apply the budget-stop rule (B.4).

Positions are counted in generated tokens. A probe at position p sees the prompt plus the
first p generated tokens. Hidden states of the token at position t (0-based) belong to the
segment that contains t.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from bob.runtime.detokenize import token_texts
from bob.runtime.hf import Runtime
from bob.signals.checkpoints import CheckpointDetector, DetectorConfig
from bob.signals.drift import drifts_from_sums, merge_segments
from bob.signals.probe import THINK_CLOSE, Prober
from bob.signals.tokenstats import DEFAULT_TOP_K, segment_summary, token_stats

GRID = "grid"
CANDIDATE_LAYERS = (7, 14, 18, 21, 24, 27)


@dataclass(frozen=True)
class AnnotatorConfig:
    layers: tuple[int, ...] = CANDIDATE_LAYERS
    grid: int = 128
    templates: tuple[str, ...] = ("deer",)
    eat: bool = True
    cached_token_cap: int = 100_000
    prefill_chunk: int = 1024
    logits_chunk: int = 256
    top_k: int = DEFAULT_TOP_K
    group_window: int = 256
    detector: DetectorConfig = field(default_factory=DetectorConfig)


@dataclass
class TraceAnnotation:
    meta: dict[str, Any]
    checkpoints: list[dict[str, Any]]
    arrays: dict[str, np.ndarray]


def _group_conf_prefix(conf: np.ndarray, window: int) -> np.ndarray:
    """g[p] = lowest group confidence over the first p tokens (p = 0..n)."""
    n = len(conf)
    out = np.full(n + 1, np.nan)
    if n == 0:
        return out
    csum = np.concatenate([[0.0], np.cumsum(conf, dtype=np.float64)])
    for p in range(1, min(window, n) + 1):
        out[p] = csum[p] / p
    if n > window:
        win = (csum[window:] - csum[:-window]) / window  # win[i] = mean of conf[i:i+window]
        running = np.minimum.accumulate(win)
        out[window:] = running
    return out


def _finite(x: float | None) -> float | None:
    """NaN (no previous segment) becomes None, so the JSON logs stay strict."""
    return None if x is None or math.isnan(x) else float(x)


def _micro_batches(lengths: Sequence[int], per_row_extra: int, budget: int) -> list[list[int]]:
    """Group indices of ascending `lengths` so rows * (max length + extra) <= budget."""
    groups: list[list[int]] = []
    cur: list[int] = []
    for i, n in enumerate(lengths):
        width = n + per_row_extra
        if cur and (len(cur) + 1) * width > budget:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


class Annotator:
    def __init__(
        self,
        runtime: Runtime,
        tokenizer,
        eos_ids: Sequence[int],
        config: AnnotatorConfig | None = None,
    ) -> None:
        self.cfg = config or AnnotatorConfig()
        missing = set(self.cfg.layers) - set(runtime.capture_layers)
        if missing:
            raise ValueError(f"runtime does not capture layers {sorted(missing)}")
        self.rt = runtime
        self.tok = tokenizer
        self.eos_ids = set(eos_ids)
        self.prober = Prober(runtime, tokenizer, eos_ids)
        self.think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)

    def positions(self, gen_ids: Sequence[int], texts: Sequence[str]):
        """Detector checkpoints and the merged list of logged positions."""
        det = CheckpointDetector(self.cfg.detector)
        for t in texts:
            det.push(t)
        try:
            reasoning_end = list(gen_ids).index(self.think_close_id)
        except ValueError:
            reasoning_end = len(gen_ids)
        grid = set(range(self.cfg.grid, reasoning_end, self.cfg.grid))
        by_pos = {cp.position: cp for cp in det.checkpoints}
        positions = sorted(set(by_pos) | grid)
        return det.checkpoints, by_pos, grid, positions, reasoning_end

    @torch.inference_mode()
    def annotate(
        self, prompt_ids: Sequence[int], gen_ids: Sequence[int], meta: dict[str, Any] | None = None
    ) -> TraceAnnotation:
        cfg, rt = self.cfg, self.rt
        t_start = time.perf_counter()
        prompt_ids, gen_ids = list(prompt_ids), list(gen_ids)
        n_prompt, n_gen = len(prompt_ids), len(gen_ids)
        if n_gen == 0:
            raise ValueError("empty trace")
        texts = token_texts(self.tok, gen_ids)
        detector_cps, by_pos, grid, positions, reasoning_end = self.positions(gen_ids, texts)
        bounds = [*positions, n_gen] if not positions or positions[-1] != n_gen else positions
        n_seg = len(bounds)
        seg_of_token = np.searchsorted(np.array(bounds), np.arange(n_gen), side="right")
        seg_index = torch.as_tensor(seg_of_token, device=rt.device)

        layers = list(cfg.layers)
        hidden_size = rt.model.config.hidden_size
        seg_sums = torch.zeros(
            (n_seg, len(layers), hidden_size), dtype=torch.float32, device=rt.device
        )
        stats = {k: torch.zeros(n_gen, dtype=torch.float32) for k in ("entropy", "conf", "logprob")}
        gen_t = torch.as_tensor(gen_ids, dtype=torch.long, device=rt.device)

        def on_chunk(_i: int, start: int, out) -> None:
            q = out.hidden.shape[1]
            abs_pos = torch.arange(start, start + q, device=rt.device)
            # Hidden states of generated tokens.
            gen_mask = abs_pos >= n_prompt
            if gen_mask.any():
                t_idx = abs_pos[gen_mask] - n_prompt
                seg = seg_index[t_idx]
                for li, layer in enumerate(layers):
                    h = out.captured[layer][0][gen_mask].float()
                    seg_sums[:, li].index_add_(0, seg, h)
            # Logits at position a predict generated token a - n_prompt + 1.
            pred = (abs_pos >= n_prompt - 1) & (abs_pos <= n_prompt + n_gen - 2)
            idx = torch.nonzero(pred).flatten()
            for s in range(0, len(idx), cfg.logits_chunk):
                sub = idx[s : s + cfg.logits_chunk]
                logits = rt.logits(out.hidden[0, sub])
                t_next = abs_pos[sub] - n_prompt + 1
                st = token_stats(logits, gen_t[t_next], cfg.top_k)
                for k, arr in stats.items():
                    arr[t_next.cpu()] = st[k].cpu()

        batch = rt.new_batch()
        rt.prefill(batch, [prompt_ids + gen_ids], chunk=cfg.prefill_chunk, on_chunk=on_chunk)
        # Token 0's distribution comes from the prompt's last position, which the loop above
        # covers (abs_pos == n_prompt - 1).
        t_prefill = time.perf_counter() - t_start

        # Probes in micro-batches under the cached-token cap.
        per_row_extra = self.prober.reserve_for(cfg.templates) + 1
        budget = max(cfg.cached_token_cap - batch.cached_tokens(), 1)
        lengths = [n_prompt + p for p in positions]
        probes: dict[int, dict[str, Any]] = {p: {} for p in positions}
        eat: dict[int, float] = {}
        t_probe0 = time.perf_counter()
        for group in _micro_batches(lengths, per_row_extra, budget):
            g_len = [lengths[i] for i in group]
            for k, template in enumerate(cfg.templates):
                results, eat_vals = self.prober.answer(
                    batch, [0] * len(group), g_len, template, with_eat=cfg.eat and k == 0
                )
                for j, i in enumerate(group):
                    probes[positions[i]][template] = asdict(results[j])
                    if eat_vals is not None:
                        eat[positions[i]] = eat_vals[j]
        forced = None
        finished = gen_ids[-1] in self.eos_ids
        if not finished:
            res, _ = self.prober.answer(batch, [0], [n_prompt + n_gen], "forced")
            forced = asdict(res[0])
        t_probe = time.perf_counter() - t_probe0

        # Per-checkpoint records.
        conf_np = stats["conf"].numpy()
        ent_np = stats["entropy"].numpy()
        gconf = _group_conf_prefix(conf_np, cfg.group_window)
        sums_np = seg_sums.cpu().numpy()
        counts = np.diff([0, *bounds])
        det_positions = [cp.position for cp in detector_cps]
        drift_by_layer: dict[int, dict[int, float]] = {}
        if det_positions:
            det_bounds = det_positions
            dsums, dcounts = merge_segments(sums_np, counts, det_bounds, bounds)
            for li, layer in enumerate(layers):
                d = drifts_from_sums(dsums[:, li], dcounts)
                drift_by_layer[layer] = dict(zip(det_positions, d, strict=True))
        records = []
        prev_det = 0
        for idx, p in enumerate(positions):
            cp = by_pos.get(p)
            # A detector checkpoint's segment runs from the previous detector checkpoint
            # (as online and for drift). A grid-only point covers the last `grid` tokens.
            start = prev_det if cp is not None else max(0, p - cfg.grid)
            records.append(
                {
                    "checkpoint_idx": idx,
                    "position": p,
                    "detected_at": cp.detected_at if cp else p,
                    "trigger": cp.trigger if cp else GRID,
                    "trigger_text": cp.trigger_text if cp else "",
                    "is_detector": cp is not None,
                    "is_grid": p in grid,
                    "segment_tokens": p - start,
                    "entropy": segment_summary(ent_np[start:p]),
                    "group_conf": float(gconf[p]),
                    "drift": {str(layer): _finite(drift_by_layer[layer][p]) for layer in layers}
                    if cp is not None
                    else None,
                    "probes": probes[p],
                    "eat": eat.get(p),
                }
            )
            if cp is not None:
                prev_det = p

        out_meta = {
            **(meta or {}),
            "prompt_tokens": n_prompt,
            "gen_tokens": n_gen,
            "finished": finished,
            "reasoning_end": reasoning_end,
            "think_close_pos": reasoning_end if reasoning_end < n_gen else None,
            "text": "".join(texts),
            "layers": layers,
            "grid": cfg.grid,
            "templates": list(cfg.templates),
            "n_detector_checkpoints": len(detector_cps),
            "n_positions": len(positions),
            "forced": forced,
            "timing": {
                "prefill_s": t_prefill,
                "probe_s": t_probe,
                "total_s": time.perf_counter() - t_start,
            },
        }
        arrays = {
            "gen_ids": np.asarray(gen_ids, dtype=np.int32),
            "entropy": ent_np.astype(np.float32),
            "conf": conf_np.astype(np.float32),
            "logprob": stats["logprob"].numpy().astype(np.float32),
            "seg_bounds": np.asarray(bounds, dtype=np.int32),
            "seg_counts": np.asarray(counts, dtype=np.int32),
            "seg_sums": sums_np.astype(np.float32),
            "layers": np.asarray(layers, dtype=np.int32),
        }
        return TraceAnnotation(meta=out_meta, checkpoints=records, arrays=arrays)
