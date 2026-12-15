"""Online decoding loop, brake side (spec path P-Online, B.2). Branching comes in P5.

One row per (problem, sample). Each step samples a token per row from that row's own
generator, feeds all rows in one batch, then runs the detector, drift and probes. A
row stops when the policy brakes, at EOS, or at the token cap (budget stop, B.4).

Order within a step: sample token t from the logits of the previous step, feed it (which
yields its hidden state and the next logits), push its text to the detector. A checkpoint
therefore always has the hidden states of every token before `detected_at`.

With `policy=None` the loop never brakes (plain CoT). `probe_all=True` probes every
detector checkpoint anyway and discards the result, which is what T1 checks.

The GPU-wide cap counts padded cache columns. A new problem is admitted only when the
batch would still fit. If the running batch outgrows the cap, the most recently admitted
row is evicted: its cache is dropped, its tokens and generator are kept, and it is later
re-admitted by prefilling its prompt plus generated tokens (recomputation is logged, not
charged, B.6 rule 7).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from bob.controller.policy import (
    Action,
    BrakeParams,
    BudgetState,
    ProbeView,
    SignalTracker,
    decide,
)
from bob.grading.extract import last_boxed
from bob.runtime.detokenize import IncrementalDetokenizer
from bob.runtime.hf import Runtime, make_generator, sample_token
from bob.signals.checkpoints import CheckpointDetector, DetectorConfig
from bob.signals.drift import drift as drift_fn
from bob.signals.probe import THINK_CLOSE, Prober, ProbeResult
from bob.signals.tokenstats import token_stats


@dataclass(frozen=True)
class OnlineConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = -1
    max_new_tokens: int = 16_384
    problem_cap: int | None = None  # default 2 x max_new_tokens (B.6 rule 9)
    drift_layer: int = 21
    cached_token_cap: int = 100_000
    max_rows: int = 64
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    template_id: str = "deer"
    probe_all: bool = False


@dataclass(frozen=True)
class OnlineRequest:
    problem_id: str
    seed: int
    sample_idx: int
    sample_seed: int
    prompt_ids: tuple[int, ...]


def probe_view(res: ProbeResult) -> ProbeView:
    return ProbeView(
        normalized=res.normalized,
        valid=res.is_valid(),
        conf=res.conf_geo,
        think_close=res.think_close,
    )


def probe_cost(res: ProbeResult, params: BrakeParams | None) -> int:
    """Tokens a policy is charged for one probe (B.6 rule 2)."""
    if params is not None and params.reads_think_close:
        return res.tokens
    return res.answer_tokens


@dataclass
class _Row:
    req: OnlineRequest
    gen: torch.Generator
    detector: CheckpointDetector
    detok: IncrementalDetokenizer
    tracker: SignalTracker | None
    ids: list[int] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    conf: list[float] = field(default_factory=list)
    hidden: list[torch.Tensor] = field(default_factory=list)  # layer-L states since last cp
    last_cp: int = 0
    prev_mean: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    g_probe: int = 0
    probe_prompt_tokens: int = 0
    n_probes: int = 0
    last_valid: ProbeResult | None = None
    done: bool = False
    result: dict[str, Any] | None = None
    recomputed_tokens: int = 0


class OnlineEngine:
    def __init__(
        self,
        runtime: Runtime,
        tokenizer,
        eos_ids: Sequence[int],
        config: OnlineConfig | None = None,
    ) -> None:
        self.cfg = config or OnlineConfig()
        if self.cfg.drift_layer not in runtime.capture_layers:
            raise ValueError(f"runtime must capture drift layer {self.cfg.drift_layer}")
        self.rt = runtime
        self.tok = tokenizer
        self.eos_ids = set(eos_ids)
        self.prober = Prober(runtime, tokenizer, eos_ids)
        self.think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)

    # Admission and eviction --------------------------------------------------------------

    def _footprint_with(self, batch, extra_len: int) -> int:
        width = max(batch.width, extra_len)
        return (batch.size + 1) * width + self.prober.reserve_for([self.cfg.template_id])

    def _admit(self, batch, rows: list[_Row], waiting: list[_Row]) -> None:
        while waiting and len(rows) < self.cfg.max_rows:
            row = waiting[0]
            seq = list(row.req.prompt_ids) + row.ids
            if rows and self._footprint_with(batch, len(seq)) > self.cfg.cached_token_cap:
                break
            waiting.pop(0)
            h = self.rt.prefill(batch, [seq])
            row.logits = self.rt.logits(h)[0]
            if row.ids:
                row.recomputed_tokens += len(seq)
            rows.append(row)

    def _evict_if_needed(self, batch, rows: list[_Row], waiting: list[_Row]) -> None:
        reserve = self.prober.reserve_for([self.cfg.template_id])
        while len(rows) > 1 and batch.cached_tokens() + reserve > self.cfg.cached_token_cap:
            victim = rows.pop()  # most recently admitted
            self.rt.select(batch, list(range(len(rows))))
            victim.logits = None
            waiting.insert(0, victim)

    # Main loop ----------------------------------------------------------------------------

    def run(
        self, requests: Sequence[OnlineRequest], policy: BrakeParams | None
    ) -> list[dict[str, Any]]:
        cfg = self.cfg
        problem_cap = cfg.problem_cap or 2 * cfg.max_new_tokens
        all_rows = [
            _Row(
                req=r,
                gen=make_generator(r.sample_seed, self.rt.device),
                detector=CheckpointDetector(cfg.detector),
                detok=IncrementalDetokenizer(self.tok),
                tracker=SignalTracker(policy) if policy is not None else None,
            )
            for r in requests
        ]
        waiting = list(all_rows)
        rows: list[_Row] = []
        batch = self.rt.new_batch()
        self._admit(batch, rows, waiting)
        while rows:
            toks = [
                sample_token(r.logits, cfg.temperature, cfg.top_p, cfg.top_k, r.gen) for r in rows
            ]
            stats = token_stats(
                torch.stack([r.logits for r in rows]), torch.tensor(toks, device=self.rt.device)
            )
            ent, conf = stats["entropy"].tolist(), stats["conf"].tolist()
            out = self.rt.decode_step(batch, toks)
            logits = self.rt.logits(out.hidden[:, -1])
            hid = out.captured[cfg.drift_layer][:, -1].float()
            fired: list[tuple[int, Any]] = []
            for i, (r, t) in enumerate(zip(rows, toks, strict=True)):
                r.ids.append(t)
                r.entropy.append(ent[i])
                r.conf.append(conf[i])
                r.hidden.append(hid[i])
                r.logits = logits[i]
                for cp in r.detector.push(r.detok.push(t)):
                    fired.append((i, cp))
            self._handle_checkpoints(batch, rows, fired, policy, problem_cap)
            for r in rows:
                if r.done:
                    continue
                if r.ids[-1] in self.eos_ids:
                    self._finish_natural(r)
                elif len(r.ids) >= cfg.max_new_tokens:
                    self._finish_budget(batch, rows, r, policy)
            keep = [i for i, r in enumerate(rows) if not r.done]
            if len(keep) < len(rows):
                self.rt.select(batch, keep)
                rows = [rows[i] for i in keep]
            self._evict_if_needed(batch, rows, waiting)
            self._admit(batch, rows, waiting)
        return [r.result for r in all_rows]

    def _segment_drift(self, r: _Row, position: int) -> float:
        n = position - r.last_cp
        seg = torch.stack(r.hidden[:n]).mean(dim=0)
        r.hidden = r.hidden[n:]
        r.last_cp = position
        d = float("nan") if r.prev_mean is None else drift_fn(seg.cpu().numpy(), r.prev_mean)
        r.prev_mean = seg.cpu().numpy()
        return d

    def _handle_checkpoints(self, batch, rows, fired, policy, problem_cap) -> None:
        if not fired:
            return
        cfg = self.cfg
        plan = []  # (row index, checkpoint, drift, wants probe)
        for i, cp in fired:
            r = rows[i]
            d = self._segment_drift(r, cp.position)
            wants = cfg.probe_all or (r.tracker is not None and r.tracker.should_probe(cp.position))
            plan.append((i, cp, d, wants))
        # One probe batch for every checkpoint that wants one this step. A row that fires
        # two checkpoints in one step is probed at both, and decisions run in order.
        probe_items = [(i, cp) for i, cp, _, w in plan if w]
        results: dict[tuple[int, int], ProbeResult] = {}
        if probe_items:
            res, _ = self.prober.answer(
                batch,
                [i for i, _ in probe_items],
                [len(rows[i].req.prompt_ids) + cp.position for i, cp in probe_items],
                cfg.template_id,
            )
            for (i, cp), pr in zip(probe_items, res, strict=True):
                results[(i, cp.index)] = pr
        for i, cp, d, wants in plan:
            r = rows[i]
            if r.done:
                continue
            pr = results.get((i, cp.index)) if wants else None
            record: dict[str, Any] = {
                "checkpoint_idx": cp.index,
                "position": cp.position,
                "detected_at": cp.detected_at,
                "trigger": cp.trigger,
                "trigger_text": cp.trigger_text,
                "segment_tokens": cp.segment_tokens,
                "drift": d,
                "probe": asdict(pr) if pr is not None else None,
            }
            if r.tracker is not None:
                view = probe_view(pr) if pr is not None else None
                if pr is not None:
                    r.g_probe += probe_cost(pr, policy)
                    r.probe_prompt_tokens += pr.prompt_tokens
                    r.n_probes += 1
                    if pr.is_valid():
                        r.last_valid = pr
                state = r.tracker.update(cp.position, cp.detected_at, d, view)
                used = len(r.ids) + r.g_probe
                decision = decide(state, BudgetState(used, problem_cap), policy)
                record.update(
                    stability=state.stability,
                    drift_stall=state.drift_stall,
                    decision=decision.action.value,
                    reason=decision.reason,
                )
                r.records.append(record)
                if decision.action is Action.BRAKE:
                    self._finish(
                        r,
                        stop="brake",
                        answer=pr.answer,
                        g_reason=cp.detected_at,
                        g_final=0,
                        stop_position=cp.position,
                    )
            else:
                r.records.append(record)

    def _finish(self, r: _Row, *, stop: str, answer, g_reason: int, g_final: int, **extra) -> None:
        r.done = True
        r.result = {
            "problem_id": r.req.problem_id,
            "seed": r.req.seed,
            "sample_idx": r.req.sample_idx,
            "sample_seed": r.req.sample_seed,
            "prompt_tokens": len(r.req.prompt_ids),
            "stop_reason": stop,
            "answer": answer,
            "g_reason": g_reason,
            "g_probe": r.g_probe,
            "g_final": g_final,
            "total_generated": g_reason + r.g_probe + g_final,
            "probe_prompt_tokens": r.probe_prompt_tokens,
            "n_probes": r.n_probes,
            "gen_ids": list(r.ids),
            "text": r.detector.text,
            "entropy": np.asarray(r.entropy, dtype=np.float32),
            "conf": np.asarray(r.conf, dtype=np.float32),
            "checkpoints": r.records,
            "recomputed_tokens": r.recomputed_tokens,
            **extra,
        }

    def _finish_natural(self, r: _Row) -> None:
        try:
            g_reason = r.ids.index(self.think_close_id) + 1
        except ValueError:
            g_reason = len(r.ids)
        box = last_boxed(r.detector.text)
        self._finish(
            r,
            stop="eos",
            answer=None if box is None else f"\\boxed{{{box}}}",
            g_reason=g_reason,
            g_final=len(r.ids) - g_reason,
        )

    def _finish_budget(self, batch, rows, r: _Row, policy) -> None:
        """Token cap reached: last valid probe answer, else a forced answer (B.4)."""
        try:
            g_reason = r.ids.index(self.think_close_id) + 1
        except ValueError:
            g_reason = len(r.ids)
        g_final = len(r.ids) - g_reason
        if r.last_valid is not None:
            self._finish(
                r, stop="budget", answer=r.last_valid.answer, g_reason=g_reason, g_final=g_final
            )
            return
        i = rows.index(r)
        res, _ = self.prober.answer(batch, [i], [len(r.req.prompt_ids) + len(r.ids)], "forced")
        self._finish(
            r,
            stop="budget_forced",
            answer=res[0].answer,
            g_reason=g_reason,
            g_final=g_final + res[0].tokens,
        )
