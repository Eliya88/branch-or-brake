"""Controller (spec module 4, B.4): signal tracking and the brake decision.

The online loop and the replay simulator both feed checkpoints through the same
`SignalTracker` and call the same `decide`, so a brake-only policy makes the same
decisions online and in replay whenever the signals agree (T5).

`decide` is a pure function of (SignalState, BudgetState, BrakeParams). Nothing in this
package may import grading or label code (T6 checks this statically).

Brake rule (B.4): at a checkpoint that ran a fresh probe,
    stability >= K  AND  (confidence >= lambda_c  OR  drift stalled for m segments)
where stability counts consecutive identical, non-empty, non-hedged normalized answers over
probed checkpoints, and a segment is stalled when its drift < delta_d. With
`drift_above=True` the drift arm counts segments with drift > delta_d instead (P3 found
that high drift, not low, goes with safe stops on the pilot). With `drift_ema=True` the
arm tests an exponential moving average of drift (seeded with the first drift value, the
same EMA as `bob.analysis.objective2`) instead of the current value. A checkpoint only
probes when at least `probe_spacing` tokens passed since the last probe (g in B.4). The
first probe needs `probe_spacing` tokens from the start of generation.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bob.signals.probe_result import ProbeResult


class Action(enum.StrEnum):
    CONTINUE = "continue"
    BRAKE = "brake"
    BRANCH = "branch"


@dataclass(frozen=True)
class BrakeParams:
    """Brake-side policy parameters. Defaults are placeholders until FREEZE-1."""

    stability_k: int = 2
    lambda_c: float = 0.95
    use_confidence: bool = True
    use_drift: bool = True
    drift_delta: float = 0.05
    drift_m: int = 2
    drift_above: bool = False  # drift arm fires on drift > delta_d instead of < delta_d
    drift_ema: bool = False  # drift arm tests the drift EMA instead of the current drift
    drift_ema_alpha: float = 0.3
    probe_spacing: int = 128
    template_id: str = "deer"
    reads_think_close: bool = False  # DEER-style: also require `</think>` after the answer


@dataclass(frozen=True)
class ProbeView:
    """What the controller may see of a probe: no gold, no correctness."""

    normalized: str | None
    valid: bool
    conf: float | None
    think_close: bool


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


@dataclass(frozen=True)
class SignalState:
    position: int
    detected_at: int
    probed: bool
    probe: ProbeView | None
    stability: int
    drift: float | None
    drift_stall: int
    drift_ema: float | None = None


@dataclass(frozen=True)
class BudgetState:
    tokens_used: int  # G_reason + G_probe + G_final so far, all branches
    problem_cap: int | None = None


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str


class SignalTracker:
    """Running stability and drift-stall counts for one branch."""

    def __init__(self, params: BrakeParams) -> None:
        self.params = params
        self.last_probe_position = 0
        self.stability = 0
        self.last_answer: str | None = None
        self.drift_stall = 0
        self.drift_ema: float | None = None

    def should_probe(self, position: int) -> bool:
        return position - self.last_probe_position >= self.params.probe_spacing

    def update(
        self, position: int, detected_at: int, drift: float | None, probe: ProbeView | None
    ) -> SignalState:
        p = self.params
        if drift is not None and not math.isnan(drift):
            if self.drift_ema is None:
                self.drift_ema = drift
            else:
                self.drift_ema += p.drift_ema_alpha * (drift - self.drift_ema)
            x = self.drift_ema if p.drift_ema else drift
            hit = x > p.drift_delta if p.drift_above else x < p.drift_delta
            self.drift_stall = self.drift_stall + 1 if hit else 0
        if probe is not None:
            self.last_probe_position = position
            if probe.valid and probe.normalized == self.last_answer:
                self.stability += 1
            elif probe.valid:
                self.stability = 1
            else:
                self.stability = 0
            self.last_answer = probe.normalized if probe.valid else None
        return SignalState(
            position=position,
            detected_at=detected_at,
            probed=probe is not None,
            probe=probe,
            stability=self.stability,
            drift=drift,
            drift_stall=self.drift_stall,
            drift_ema=self.drift_ema,
        )


def decide(state: SignalState, budget: BudgetState, params: BrakeParams) -> Decision:
    """Brake-only decision. BRAKE and BRANCH are only decided at freshly probed checkpoints."""
    if budget.problem_cap is not None and budget.tokens_used >= budget.problem_cap:
        return Decision(Action.CONTINUE, "budget_exhausted")
    if not state.probed or state.probe is None:
        return Decision(Action.CONTINUE, "no_probe")
    if state.stability < params.stability_k:
        return Decision(Action.CONTINUE, "unstable")
    if params.reads_think_close and not state.probe.think_close:
        return Decision(Action.CONTINUE, "no_think_close")
    conf = state.probe.conf
    if params.use_confidence and conf is not None and conf >= params.lambda_c:
        return Decision(Action.BRAKE, "stable_confident")
    if params.use_drift and state.drift_stall >= params.drift_m:
        return Decision(Action.BRAKE, "stable_drift_stalled")
    return Decision(Action.CONTINUE, "stable_not_confident")
