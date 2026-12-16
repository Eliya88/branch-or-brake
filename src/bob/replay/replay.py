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

`select` picks the checkpoints the policy sees (default: detector checkpoints). Baselines
use it: DEER sees only "Wait" transitions, Dynasor-CoT only the fixed token grid.
`replay_eat` replays the EAT baseline (C.8), which reads the logged EAT at every logged
position and stops by its own variance rule.

Each result names where its answer came from (`answer_position`, `answer_template`), so
analysis code can look up the graded label without regrading. Replay itself never reads
labels (T6).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from bob.controller.baselines import EatParams, EatTracker
from bob.controller.policy import (
    Action,
    BrakeParams,
    BudgetState,
    SignalTracker,
    decide,
    probe_cost,
    probe_view,
)
from bob.grading.extract import last_boxed
from bob.signals.probe_result import ProbeResult


def _probe(d: dict[str, Any] | None) -> ProbeResult | None:
    return None if d is None else ProbeResult(**d)


EAT_INSERTED_TOKENS = 1  # `</think>` is a single token for R1-Distill (C.7)


def is_detector(rec: dict[str, Any]) -> bool:
    return rec.get("is_detector", True)


def replay(
    meta: dict[str, Any],
    checkpoints: Sequence[dict[str, Any]],
    policy: BrakeParams | None,
    drift_layer: int | None,
    max_new_tokens: int,
    problem_cap: int | None = None,
    select: Callable[[dict[str, Any]], bool] = is_detector,
) -> dict[str, Any]:
    """Replay one trace. `checkpoints` are annotation records (or online records, which
    carry a single `probe`). A record's `drift` is either a float or a dict by layer, read
    at `drift_layer`."""
    problem_cap = problem_cap or 2 * max_new_tokens
    tracker = SignalTracker(policy) if policy is not None else None
    g_probe = n_probes = probe_prompt = 0
    last_valid: ProbeResult | None = None
    last_valid_pos = None
    decisions = []
    if tracker is not None:
        for rec in checkpoints:
            if not select(rec):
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
                    last_valid, last_valid_pos = pr, pos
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
                    answer_position=pos,
                    answer_template=policy.template_id,
                    stop_position=pos,
                    decisions=decisions,
                )
    template = policy.template_id if policy is not None else None
    return _end_of_trace(
        meta, g_probe, n_probes, probe_prompt, last_valid, last_valid_pos, template, decisions
    )


def replay_eat(
    meta: dict[str, Any],
    checkpoints: Sequence[dict[str, Any]],
    params: EatParams,
    template_id: str = "deer",
    select: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    """Replay the EAT baseline over one trace's logged positions (all of them by default).

    EAT appends `</think>` (one token) and reads the entropy of the next token. That costs
    no generated tokens, but each evaluation inserts one processed token
    (`eat_prompt_tokens`, B.6 rule 4). On a stop the answer comes from the logged
    `template_id` probe at that position: its answer tokens are charged to G_final and its
    template tokens to `probe_prompt_tokens`. This approximates EAT, which writes its own
    conclusion after `</think>`, and treats it the same way as a probe stop. With no stop
    the trace ends as plain CoT does.
    """
    tracker = EatTracker(params)
    n_evals = 0
    for rec in checkpoints:
        if select is not None and not select(rec):
            continue
        eat = rec.get("eat")
        if eat is None or math.isnan(eat):
            continue
        n_evals += 1
        if tracker.update(eat):
            pr = _probe(rec["probes"][template_id])
            return _result(
                meta,
                stop="eat",
                answer=pr.answer,
                g_reason=rec["detected_at"],
                g_probe=0,
                g_final=probe_cost(pr, None),
                n_probes=0,
                probe_prompt=pr.prompt_tokens,
                answer_position=rec["position"],
                answer_template=template_id,
                stop_position=rec["position"],
                n_evals=n_evals,
                eat_prompt_tokens=n_evals * EAT_INSERTED_TOKENS,
            )
    return _end_of_trace(
        meta,
        0,
        0,
        0,
        None,
        None,
        None,
        [],
        n_evals=n_evals,
        eat_prompt_tokens=n_evals * EAT_INSERTED_TOKENS,
    )


def _end_of_trace(
    meta, g_probe, n_probes, probe_prompt, last_valid, last_valid_pos, template, decisions, **extra
) -> dict[str, Any]:
    """The trace ran to its end: EOS, else the budget stop (B.4)."""
    n_gen = meta["gen_tokens"]
    think = meta.get("think_close_pos")
    g_reason_full = think + 1 if think is not None else n_gen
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
            answer_position=None,
            answer_template=None,
            decisions=decisions,
            **extra,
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
            answer_position=last_valid_pos,
            answer_template=template,
            decisions=decisions,
            **extra,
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
        probe_prompt=probe_prompt + forced.prompt_tokens,
        answer_position=n_gen,
        answer_template="forced",
        decisions=decisions,
        **extra,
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
