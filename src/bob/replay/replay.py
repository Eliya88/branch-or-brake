"""Replay of brake-only policies over annotation logs (spec path P-Replay, module 9, B.6).

Replay walks the detector checkpoints of an annotated trace through the same
`SignalTracker` and `decide` the online loop uses. It reads a probe only where the
policy's own schedule would have run one, and charges only those probes (B.6 rule 2).

Stopping rules, identical to the online loop:

* BRAKE at a checkpoint: answer = that probe's answer, G_reason = tokens generated when the
  checkpoint was detected (`detected_at`), G_final = 0.
* The trace finished (EOS): answer = last box of the whole text, G_reason = tokens up to
  and including `</think>`, G_final = the rest.
* The trace hit the token cap: the last valid probe answer if there is one, else the
  annotated forced answer, charged to G_final (B.4 budget stop).

`policy=None` replays plain CoT (no probes).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from bob.controller.policy import Action, BrakeParams, BudgetState, SignalTracker, decide
from bob.grading.extract import last_boxed
from bob.runtime.online import probe_cost, probe_view
from bob.signals.probe import ProbeResult


def _probe(d: dict[str, Any] | None) -> ProbeResult | None:
    return None if d is None else ProbeResult(**d)


def replay(
    meta: dict[str, Any],
    checkpoints: Sequence[dict[str, Any]],
    policy: BrakeParams | None,
    drift_layer: int,
    max_new_tokens: int,
    problem_cap: int | None = None,
) -> dict[str, Any]:
    """Replay one trace. `checkpoints` are annotation records (or online records, which
    carry a single `probe`)."""
    problem_cap = problem_cap or 2 * max_new_tokens
    n_gen = meta["gen_tokens"]
    think = meta.get("think_close_pos")
    g_reason_full = think + 1 if think is not None else n_gen
    tracker = SignalTracker(policy) if policy is not None else None
    g_probe = n_probes = probe_prompt = 0
    last_valid: ProbeResult | None = None
    decisions = []
    if tracker is not None:
        for rec in checkpoints:
            if not rec.get("is_detector", True):
                continue
            pos = rec["position"]
            drift = rec["drift"]
            if isinstance(drift, dict):
                drift = drift[str(drift_layer)]
            pr = None
            if tracker.should_probe(pos):
                raw = rec["probes"][policy.template_id] if "probes" in rec else rec.get("probe")
                if raw is None:
                    raise ValueError(f"no logged probe at position {pos}")
                pr = _probe(raw)
                g_probe += probe_cost(pr, policy)
                probe_prompt += pr.prompt_tokens
                n_probes += 1
                if pr.is_valid():
                    last_valid = pr
            state = tracker.update(pos, rec["detected_at"], drift, probe_view(pr) if pr else None)
            decision = decide(state, BudgetState(rec["detected_at"] + g_probe, problem_cap), policy)
            decisions.append((pos, decision.action.value, decision.reason))
            if decision.action is Action.BRAKE:
                return _result(
                    meta,
                    stop="brake",
                    answer=pr.answer,
                    g_reason=rec["detected_at"],
                    g_probe=g_probe,
                    g_final=0,
                    n_probes=n_probes,
                    probe_prompt=probe_prompt,
                    stop_position=pos,
                    decisions=decisions,
                )
    if meta["finished"]:
        box = last_boxed(meta["text"])
        return _result(
            meta,
            stop="eos",
            answer=None if box is None else f"\\boxed{{{box}}}",
            g_reason=g_reason_full,
            g_probe=g_probe,
            g_final=n_gen - g_reason_full,
            n_probes=n_probes,
            probe_prompt=probe_prompt,
            decisions=decisions,
        )
    if last_valid is not None:
        return _result(
            meta,
            stop="budget",
            answer=last_valid.answer,
            g_reason=g_reason_full,
            g_probe=g_probe,
            g_final=n_gen - g_reason_full,
            n_probes=n_probes,
            probe_prompt=probe_prompt,
            decisions=decisions,
        )
    forced = _probe(meta.get("forced"))
    if forced is None:
        raise ValueError("unfinished trace without a forced answer")
    return _result(
        meta,
        stop="budget_forced",
        answer=forced.answer,
        g_reason=g_reason_full,
        g_probe=g_probe,
        g_final=n_gen - g_reason_full + forced.tokens,
        n_probes=n_probes,
        probe_prompt=probe_prompt,
        decisions=decisions,
    )


def _result(meta, *, stop, answer, g_reason, g_probe, g_final, n_probes, probe_prompt, **extra):
    keys = ("problem_id", "seed", "sample_idx")
    return {
        **{k: meta.get(k) for k in keys},
        "stop_reason": stop,
        "answer": answer,
        "g_reason": g_reason,
        "g_probe": g_probe,
        "g_final": g_final,
        "total_generated": g_reason + g_probe + g_final,
        "probe_prompt_tokens": probe_prompt,
        "n_probes": n_probes,
        **extra,
    }
