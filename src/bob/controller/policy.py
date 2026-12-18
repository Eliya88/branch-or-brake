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

Branch rule (B.4), checked only when the brake does not fire, at a freshly probed checkpoint:
    segment entropy statistic >= tau_H  AND  (k < K  OR  confidence < lambda_low)
    AND active branches < B_max  AND  total branches < max_total_branches
    AND remaining budget >= R_min  AND  cooldown elapsed
With `probe_gate=False` (row 10 ablation, entropy-only gate) the probe condition
`(k < K  OR  confidence < lambda_low)` is dropped and every other gate stays.
The remaining budget is the smaller of what the problem cap and the branch's own cap leave.
The cooldown counts probed checkpoints on the branch since it last forked or was created.
A root branch that never forked has no cooldown, unless `root_cooldown` is set: then the
root counts from the start of the trace, as if created there, so it cannot fork at its first
probe (always uncertain, since k <= 1 < K there). Added after the row 6a diagnostics: on
pilot L1-3 traces most early firings came from the first probe. `BRANCH(n)` asks for
n = min(n_new, B_max - active, max_total_branches - total) new children.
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


ENTROPY_STATS = ("mean", "max", "p90", "last")
VOTE_WEIGHTS = ("group_conf", "own_group_conf", "probe_conf", "uniform")


@dataclass(frozen=True)
class BranchParams:
    """Branch-side parameters (B.4). Defaults are placeholders until row 6a and FREEZE-1."""

    tau_h: float = 1.0  # threshold on the segment entropy statistic (nats)
    entropy_stat: str = "mean"  # which segment statistic: mean, max, p90 or last
    lambda_low: float = 0.9  # branch while confidence < lambda_low (lambda_low <= lambda_c)
    b_max: int = 3  # max concurrent branches per problem
    n_new: int = 2  # children per fork, the parent keeps decoding
    max_total_branches: int = 6  # every branch ever created, root included
    cooldown: int = 2  # probed checkpoints on a branch between its forks
    root_cooldown: bool = False  # the root also waits `cooldown` probes from the start
    r_min: int = 2048  # min remaining budget (tokens) to fork
    prune_s: float | None = None  # prune when the current group confidence < s (None: off)
    prune_window: int = 512  # sliding window of the group confidence (tokens)
    # group_conf (whole sequence), own_group_conf (own tokens only), probe_conf (ablation), uniform
    vote_weight: str = "group_conf"
    # False: drop the probe condition (k < K or conf < lambda_low), the row 10 ablation
    probe_gate: bool = True

    def __post_init__(self) -> None:
        if self.entropy_stat not in ENTROPY_STATS:
            raise ValueError(f"entropy_stat must be one of {ENTROPY_STATS}")
        if self.vote_weight not in VOTE_WEIGHTS:
            raise ValueError(f"vote_weight must be one of {VOTE_WEIGHTS}")
        if not 1 <= self.b_max <= self.max_total_branches:
            raise ValueError("need 1 <= b_max <= max_total_branches")
        if self.n_new < 1 or self.cooldown < 0 or self.prune_window < 1:
            raise ValueError("need n_new >= 1, cooldown >= 0 and prune_window >= 1")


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
    seg_entropy: float | None = None  # the BranchParams.entropy_stat of the segment


@dataclass(frozen=True)
class BudgetState:
    tokens_used: int  # G_reason + G_probe + G_final so far, all branches
    problem_cap: int | None = None
    branch_tokens: int = 0  # length of this branch, inherited prefix included
    branch_cap: int | None = None  # per-branch cap (the CoT max new tokens)

    def remaining(self) -> int | None:
        left = []
        if self.problem_cap is not None:
            left.append(self.problem_cap - self.tokens_used)
        if self.branch_cap is not None:
            left.append(self.branch_cap - self.branch_tokens)
        return min(left) if left else None


@dataclass(frozen=True)
class TreeState:
    """The problem's branch tree as the controller may see it."""

    active: int  # branches still decoding, this one included
    total: int  # branches ever created, root included
    probes_since_fork: int | None  # None: this branch never forked and was never forked


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    n: int = 0  # new children for BRANCH


class SignalTracker:
    """Running stability and drift-stall counts for one branch."""

    def __init__(self, params: BrakeParams) -> None:
        self.params = params
        self.last_probe_position = 0
        self.stability = 0
        self.last_answer: str | None = None
        self.drift_stall = 0
        self.drift_ema: float | None = None
        self.probes_since_fork: int | None = None

    def mark_fork(self) -> None:
        """This branch just forked (as parent) or was just created (as child)."""
        self.probes_since_fork = 0

    def clone(self) -> SignalTracker:
        new = SignalTracker(self.params)
        new.__dict__.update(self.__dict__)
        return new

    def should_probe(self, position: int) -> bool:
        return position - self.last_probe_position >= self.params.probe_spacing

    def update(
        self,
        position: int,
        detected_at: int,
        drift: float | None,
        probe: ProbeView | None,
        seg_entropy: float | None = None,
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
            if self.probes_since_fork is not None:
                self.probes_since_fork += 1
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
            seg_entropy=seg_entropy,
        )


def decide(
    state: SignalState,
    budget: BudgetState,
    params: BrakeParams,
    branch: BranchParams | None = None,
    tree: TreeState | None = None,
) -> Decision:
    """BRAKE, BRANCH(n) or CONTINUE. BRAKE and BRANCH are only decided at freshly probed
    checkpoints. Without `branch` (or `tree`) this is the brake-only policy."""
    if budget.problem_cap is not None and budget.tokens_used >= budget.problem_cap:
        return Decision(Action.CONTINUE, "budget_exhausted")
    if not state.probed or state.probe is None:
        return Decision(Action.CONTINUE, "no_probe")
    brake = _brake(state, params)
    if brake.action is Action.BRAKE or branch is None or tree is None:
        return brake
    fork = _branch(state, budget, params, branch, tree)
    return fork if fork is not None else brake


def _brake(state: SignalState, params: BrakeParams) -> Decision:
    assert state.probe is not None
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


def _branch(
    state: SignalState,
    budget: BudgetState,
    params: BrakeParams,
    branch: BranchParams,
    tree: TreeState,
) -> Decision | None:
    """BRANCH(n) when every gate of the branch rule passes, else None."""
    h = state.seg_entropy
    if h is None or math.isnan(h) or h < branch.tau_h:
        return None
    conf = state.probe.conf if state.probe is not None else None
    uncertain = state.stability < params.stability_k or conf is None or conf < branch.lambda_low
    if branch.probe_gate and not uncertain:
        return None
    if tree.active >= branch.b_max or tree.total >= branch.max_total_branches:
        return None
    left = budget.remaining()
    if left is not None and left < branch.r_min:
        return None
    if tree.probes_since_fork is not None and tree.probes_since_fork < branch.cooldown:
        return None
    n = min(branch.n_new, branch.b_max - tree.active, branch.max_total_branches - tree.total)
    return Decision(Action.BRANCH, "uncertain_high_entropy", n=n)
