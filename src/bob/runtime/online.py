"""Online decoding loop (spec path P-Online, B.2): brake, Branch-or-Brake and EAGer-style.

One problem per request (a problem and sample). A problem holds one or more branches, and
the batch unit is a branch row: rows of every running problem are decoded together. Each
step:

1. Token statistics (entropy, DeepConf confidence) of every row's next-token distribution.
2. EAGer-style problems fork every row whose entropy is >= theta while the problem holds
   fewer than M sequences. The child copies the row's cache and draws the same token again
   from its own generator.
3. One token per row from that row's own generator, then all rows are fed in one batch.
4. Detector, drift, segment entropy and probes at the checkpoints that fired. The
   controller decides BRAKE (the branch ends), BRANCH(n) (n children fork from the current
   state, the parent keeps decoding) or CONTINUE.
5. EOS, the per-branch cap, the problem cap (summed over branches, B.6 rule 9) and pruning
   end branches. Every branch still decoding when the problem cap is hit takes its last
   valid probe answer, or a forced answer (B.4 Budget stop).
6. A problem whose branches have all ended is voted (B.4 Vote) and finished.

Order within a step: sample token t from the logits of the previous step, feed it (which
yields its hidden state and the next logits), push its text to the detector. A checkpoint
therefore always has the hidden states of every token before `detected_at`. A BRANCH fork
copies the branch as it is at the end of the step (every token up to `detected_at`), so
children share the parent's prefix and its probe history and differ from their first new
token on. Each branch samples from its own generator, seeded from (sample seed, problem id,
branch id), so a branch's trajectory does not depend on the other branches (T11).

With `policy=None` the loop never brakes (plain CoT, or EAGer-style). `probe_all=True` probes
every detector checkpoint anyway and discards the result, which is what T1 checks.

The GPU-wide cap counts allocated cache columns (padding and free room included). Probes copy their rows' prefixes, in micro-batches
of at most `probe_token_cap` prefix tokens, so they add at most about that much on top. A new problem is admitted only when its rows
would still fit. If the running batch outgrows the cap (a fork is never deferred), every row
of the most recently admitted problem is evicted (checked after every step, and also right
after EAGer-style forks, before the step decodes): the cache is dropped, tokens and generators
are kept, and the problem is later re-admitted by prefilling each branch's prompt plus
generated tokens (recomputation is logged, not charged, B.6 rule 7).

Pruning (B.4 Prune): a branch whose current group confidence (the mean DeepConf confidence of
its last `prune_window` tokens) falls below `prune_s` is pruned, once it has generated at
least `prune_window` tokens of its own and only while another branch of the problem is still
decoding or ended with an answer. Pruned branches count in G_reason and do not vote.

A child starts its own brake evidence: its stability, last answer and last valid probe are
reset at the fork (it keeps the probe spacing), so it brakes only on K probes of its own and a
budget stop without a valid probe of its own takes a forced answer. Each branch also tracks
`own_group_conf`, the lowest group confidence over its own tokens only (the whole-sequence
value until it has a full window of them), so siblings that share a low-confidence prefix can
still differ in vote weight (`vote_weight="own_group_conf"`).

Token accounting per branch (B.6): own tokens are those generated after the fork point, so
a shared prefix is charged once, to the branch that generated it. Problem totals are sums
over branches.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from bob.aggregate.vote import Ballot, vote
from bob.branching.groupconf import GroupConfidence
from bob.branching.stats import segment_stat
from bob.controller.baselines import EagerParams, eager_should_fork
from bob.controller.policy import (
    Action,
    BrakeParams,
    BranchParams,
    BudgetState,
    SignalTracker,
    TreeState,
    decide,
    probe_cost,
    probe_view,
)
from bob.grading.extract import last_boxed
from bob.orchestration.seeding import derive_seed
from bob.runtime.detokenize import IncrementalDetokenizer
from bob.runtime.hf import GROWTH_SLACK, Runtime, make_generator, sample_token
from bob.signals.checkpoints import CheckpointDetector, DetectorConfig
from bob.signals.drift import drift as drift_fn
from bob.signals.probe import THINK_CLOSE, Prober, ProbeResult, normalize_answer
from bob.signals.tokenstats import token_stats

DEFAULT_GROUP_WINDOW = 512


@dataclass(frozen=True)
class OnlineConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = -1
    max_new_tokens: int = 16_384  # per-branch cap
    problem_cap: int | None = None  # default 2 x max_new_tokens (B.6 rule 9)
    drift_layer: int = 18  # the Objective 2 layer (P3)
    cached_token_cap: int = 100_000
    # Prefix tokens copied per probe micro-batch (None: all of a step's probes in one batch).
    # A probe copies its row's whole prefix, so peak cache is about cached_token_cap plus
    # this. A probe longer than the cap still runs, alone.
    probe_token_cap: int | None = None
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


@dataclass(eq=False)
class _Problem:
    req: OnlineRequest
    branches: list[_Row] = field(default_factory=list)
    pending: int = 0  # children decided this step, not forked yet
    result: dict[str, Any] | None = None

    def active(self) -> list[_Row]:
        return [b for b in self.branches if not b.done]

    def used(self) -> int:
        return sum(b.used() for b in self.branches)

    @property
    def done(self) -> bool:
        return all(b.done for b in self.branches)


@dataclass(eq=False)
class _Row:
    prob: _Problem
    branch_id: int
    parent_id: int | None
    fork_len: int  # generated tokens inherited from the parent
    fork_checkpoint: int | None
    fork_rule: str  # root, branch or eager
    gen: torch.Generator
    detector: CheckpointDetector
    detok: IncrementalDetokenizer
    tracker: SignalTracker | None
    gc: GroupConfidence
    own_gc: GroupConfidence | None = None  # own tokens only (children), None for the root
    ids: list[int] = field(default_factory=list)
    entropy: list[float] = field(default_factory=list)
    conf: list[float] = field(default_factory=list)
    hidden: list[torch.Tensor] = field(default_factory=list)  # layer-L states since last cp
    last_cp: int = 0
    prev_mean: np.ndarray | None = None
    logits: torch.Tensor | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    g_probe: int = 0
    probe_prompt_tokens: int = 0
    n_probes: int = 0
    last_valid: ProbeResult | None = None
    done: bool = False
    charged: int = 0
    result: dict[str, Any] | None = None
    recomputed_tokens: int = 0
    # Length of `ids` at the last EAGer fork test. A problem evicted between an EAGer fork and
    # the decode step comes back with the same logits, and must not fork on that token again.
    eager_checked: int = -1

    @property
    def req(self) -> OnlineRequest:
        return self.prob.req

    def used(self) -> int:
        """Tokens charged to this branch so far (own sampled tokens and probes)."""
        return self.charged if self.done else len(self.ids) - self.fork_len + self.g_probe


def _probe_chunks(items: Sequence[tuple], cap: int | None) -> list[list[tuple]]:
    """Split probe items (row, checkpoint, prefix length) into micro-batches whose prefix
    lengths sum to at most `cap`, in order. An item longer than `cap` gets its own batch."""
    if cap is None:
        return [list(items)] if items else []
    chunks: list[list[tuple]] = []
    cur: list[tuple] = []
    total = 0
    for it in items:
        if cur and total + it[-1] > cap:
            chunks.append(cur)
            cur, total = [], 0
        cur.append(it)
        total += it[-1]
    if cur:
        chunks.append(cur)
    return chunks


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
        self._policy: BrakeParams | None = None
        self._branch: BranchParams | None = None
        self._eager: EagerParams | None = None

    # Admission and eviction --------------------------------------------------------------

    def _reserve(self) -> int:
        return self.prober.reserve_for([self.cfg.template_id])

    def _footprint_with(self, batch, extra_len: int, extra_rows: int) -> int:
        width = max(batch.width, extra_len) + GROWTH_SLACK
        return (batch.size + extra_rows) * width + self._reserve()

    def _admit(self, batch, rows: list[_Row], running: list[_Problem], waiting) -> None:
        while waiting:
            prob = waiting[0]
            act = prob.active()
            seqs = [list(prob.req.prompt_ids) + r.ids for r in act]
            if rows and len(rows) + len(act) > self.cfg.max_rows:
                break
            longest = max(len(s) for s in seqs)
            if rows and self._footprint_with(batch, longest, len(seqs)) > self.cfg.cached_token_cap:
                break
            waiting.pop(0)
            logits = self.rt.logits(self.rt.prefill(batch, seqs))
            for j, r in enumerate(act):
                r.logits = logits[j]
                if r.ids:
                    r.recomputed_tokens += len(seqs[j])
                rows.append(r)
            running.append(prob)

    def _evict_if_needed(self, batch, rows: list[_Row], running: list[_Problem], waiting) -> None:
        while len(running) > 1 and batch.allocated_tokens() + self._reserve() > (
            self.cfg.cached_token_cap
        ):
            victim = running.pop()  # most recently admitted
            keep = [i for i, r in enumerate(rows) if r.prob is not victim]
            for r in rows:
                if r.prob is victim:
                    r.logits = None
            self.rt.select(batch, keep)
            rows[:] = [rows[i] for i in keep]
            waiting.insert(0, victim)

    # Main loop ----------------------------------------------------------------------------

    def run(
        self,
        requests: Sequence[OnlineRequest],
        policy: BrakeParams | None,
        branch: BranchParams | None = None,
        eager: EagerParams | None = None,
        on_result: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Brake-only (`policy`), Branch-or-Brake (`policy` and `branch`), EAGer-style
        (`eager`, no policy) or plain CoT (nothing). One result per request, in request
        order. `on_result` gets each problem's result as soon as it finishes, so a driver
        can save it before the rest of the batch is done."""
        if branch is not None and policy is None:
            raise ValueError("branching needs a brake policy (its probes and stability)")
        if branch is not None and eager is not None:
            raise ValueError("Branch-or-Brake and EAGer-style are separate methods")
        if branch is not None and policy is not None and branch.lambda_low > policy.lambda_c:
            raise ValueError("need lambda_low <= lambda_c (B.4)")
        self._policy, self._branch, self._eager = policy, branch, eager
        cfg = self.cfg
        window = branch.prune_window if branch is not None else DEFAULT_GROUP_WINDOW
        self._window = window
        problems = []
        for r in requests:
            prob = _Problem(r)
            prob.branches.append(
                _Row(
                    prob=prob,
                    branch_id=0,
                    parent_id=None,
                    fork_len=0,
                    fork_checkpoint=None,
                    fork_rule="root",
                    gen=make_generator(r.sample_seed, self.rt.device),
                    detector=CheckpointDetector(cfg.detector),
                    detok=IncrementalDetokenizer(self.tok),
                    tracker=SignalTracker(policy) if policy is not None else None,
                    gc=GroupConfidence(window),
                )
            )
            root = prob.branches[-1]
            if root.tracker is not None and branch is not None and branch.root_cooldown:
                root.tracker.mark_fork()
            problems.append(prob)
        waiting = list(problems)
        running: list[_Problem] = []
        self._running, self._waiting = running, waiting
        rows: list[_Row] = []
        batch = self.rt.new_batch()
        self._admit(batch, rows, running, waiting)
        while rows:
            self._step(batch, rows)
            keep = [i for i, r in enumerate(rows) if not r.done]
            if len(keep) < len(rows):
                self.rt.select(batch, keep)
                rows[:] = [rows[i] for i in keep]
            for prob in running:
                if prob.done and prob.result is None:
                    self._finish_problem(prob)
                    if on_result is not None:
                        on_result(prob.result)
            running[:] = [p for p in running if p.result is None]
            self._evict_if_needed(batch, rows, running, waiting)
            self._admit(batch, rows, running, waiting)
        return [p.result for p in problems]

    def _step(self, batch, rows: list[_Row]) -> None:
        cfg = self.cfg
        stats = token_stats(torch.stack([r.logits for r in rows]))
        ent, conf = stats["entropy"].tolist(), stats["conf"].tolist()
        if self._eager is not None:
            forked = False
            for i in range(len(rows)):  # children are appended, not revisited this step
                r = rows[i]
                if r.eager_checked == len(r.ids):
                    continue
                r.eager_checked = len(r.ids)
                n_active = len(r.prob.active())
                if eager_should_fork(ent[i], len(r.prob.branches), self._eager, n_active):
                    self._fork(batch, rows, r, 1, "eager", None)
                    ent.append(ent[i])
                    conf.append(conf[i])
                    forked = True
            if forked:  # evict before decoding, so new rows never decode over the cap
                before = list(rows)
                self._evict_if_needed(batch, rows, self._running, self._waiting)
                if len(rows) < len(before):
                    kept = {id(r) for r in rows}
                    ent = [e for e, r in zip(ent, before, strict=True) if id(r) in kept]
                    conf = [c for c, r in zip(conf, before, strict=True) if id(r) in kept]
                if not rows:
                    return
        toks = [sample_token(r.logits, cfg.temperature, cfg.top_p, cfg.top_k, r.gen) for r in rows]
        out = self.rt.decode_step(batch, toks)
        logits = self.rt.logits(out.hidden[:, -1])
        hid = out.captured[cfg.drift_layer][:, -1].float()
        fired: list[tuple[int, Any]] = []
        for i, (r, t) in enumerate(zip(rows, toks, strict=True)):
            r.ids.append(t)
            r.entropy.append(ent[i])
            r.conf.append(conf[i])
            r.gc.push(conf[i])
            if r.own_gc is not None:
                r.own_gc.push(conf[i])
            r.hidden.append(hid[i])
            r.logits = logits[i]
            for cp in r.detector.push(r.detok.push(t)):
                fired.append((i, cp))
        forks = self._handle_checkpoints(batch, rows, fired)
        problem_cap = cfg.problem_cap or 2 * cfg.max_new_tokens
        for r in list(rows):
            if r.done:
                continue
            if r.ids[-1] in self.eos_ids:
                self._finish_natural(r)
            elif len(r.ids) >= cfg.max_new_tokens:
                self._finish_budget(batch, rows, r, cap="branch")
        for prob in {id(r.prob): r.prob for r in rows}.values():
            if not prob.done and prob.used() >= problem_cap:
                for b in prob.active():
                    self._finish_budget(batch, rows, b, cap="problem")
        for r, n, cp_index in forks:
            r.prob.pending = 0
            if not r.done:
                self._fork(batch, rows, r, n, "branch", cp_index)
        for r in list(rows):
            if not r.done:
                self._maybe_prune(r)

    # Checkpoints and decisions ------------------------------------------------------------

    def _segment(self, r: _Row, position: int) -> tuple[float, float]:
        """Drift and entropy statistic of the segment that ends at `position`."""
        n = position - r.last_cp
        stat = self._branch.entropy_stat if self._branch is not None else "mean"
        h = segment_stat(r.entropy[r.last_cp : position], stat)
        seg = torch.stack(r.hidden[:n]).mean(dim=0).cpu().numpy()
        r.hidden = r.hidden[n:]
        r.last_cp = position
        d = math.nan if r.prev_mean is None else drift_fn(seg, r.prev_mean)
        r.prev_mean = seg
        return d, h

    def _handle_checkpoints(self, batch, rows, fired) -> list[tuple[_Row, int, int]]:
        """Probe, track and decide. Returns the forks to apply: (row, n children, cp)."""
        forks: list[tuple[_Row, int, int]] = []
        if not fired:
            return forks
        cfg, policy, branch = self.cfg, self._policy, self._branch
        problem_cap = cfg.problem_cap or 2 * cfg.max_new_tokens
        plan = []  # (row index, checkpoint, drift, segment entropy, wants probe)
        for i, cp in fired:
            r = rows[i]
            d, h = self._segment(r, cp.position)
            wants = cfg.probe_all or (r.tracker is not None and r.tracker.should_probe(cp.position))
            plan.append((i, cp, d, h, wants))
        # One probe batch for every checkpoint that wants one this step. A row that fires
        # two checkpoints in one step is probed at both, and decisions run in order.
        probe_items = [
            (i, cp, len(rows[i].req.prompt_ids) + cp.position) for i, cp, _, _, w in plan if w
        ]
        results: dict[tuple[int, int], ProbeResult] = {}
        for chunk in _probe_chunks(probe_items, cfg.probe_token_cap):
            res, _ = self.prober.answer(
                batch, [i for i, _, _ in chunk], [n for _, _, n in chunk], cfg.template_id
            )
            for (i, cp, _), pr in zip(chunk, res, strict=True):
                results[(i, cp.index)] = pr
        for i, cp, d, h, wants in plan:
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
                "seg_entropy": h,
                "probe": asdict(pr) if pr is not None else None,
            }
            r.records.append(record)
            if r.tracker is None:
                continue
            view = probe_view(pr) if pr is not None else None
            if pr is not None:
                r.g_probe += probe_cost(pr, policy)
                r.probe_prompt_tokens += pr.prompt_tokens
                r.n_probes += 1
                if pr.is_valid():
                    r.last_valid = pr
            state = r.tracker.update(cp.position, cp.detected_at, d, view, seg_entropy=h)
            prob = r.prob
            budget = BudgetState(
                prob.used(), problem_cap, branch_tokens=len(r.ids), branch_cap=cfg.max_new_tokens
            )
            tree = None
            if branch is not None:
                tree = TreeState(
                    active=len(prob.active()) + prob.pending,
                    total=len(prob.branches) + prob.pending,
                    probes_since_fork=r.tracker.probes_since_fork,
                )
            decision = decide(state, budget, policy, branch, tree)
            record.update(
                stability=state.stability,
                drift_stall=state.drift_stall,
                decision=decision.action.value,
                reason=decision.reason,
            )
            if decision.action is Action.BRAKE:
                self._finish(
                    r,
                    stop="brake",
                    answer=pr.answer,
                    answer_conf=pr.conf_geo,
                    own_reason=cp.detected_at - r.fork_len,
                    own_final=0,
                    stop_position=cp.position,
                )
            elif decision.action is Action.BRANCH:
                record["n_new"] = decision.n
                prob.pending += decision.n
                forks.append((r, decision.n, cp.index))
        return forks

    # Branch operations --------------------------------------------------------------------

    def _fork(self, batch, rows: list[_Row], parent: _Row, n: int, rule: str, cp_index) -> None:
        """Append n children of `parent` to the batch and the problem (parent keeps going)."""
        self.rt.fork(batch, rows.index(parent), n)
        prob = parent.prob
        for _ in range(n):
            bid = len(prob.branches)
            child = _Row(
                prob=prob,
                branch_id=bid,
                parent_id=parent.branch_id,
                fork_len=len(parent.ids),
                fork_checkpoint=cp_index,
                fork_rule=rule,
                gen=make_generator(
                    derive_seed(prob.req.sample_seed, prob.req.problem_id, bid), self.rt.device
                ),
                detector=parent.detector.clone(),
                detok=parent.detok.clone(),
                tracker=parent.tracker.clone() if parent.tracker is not None else None,
                gc=parent.gc.clone(),
                own_gc=GroupConfidence(self._window),
                ids=list(parent.ids),
                entropy=list(parent.entropy),
                conf=list(parent.conf),
                hidden=list(parent.hidden),
                last_cp=parent.last_cp,
                prev_mean=parent.prev_mean,
                logits=parent.logits,
                eager_checked=parent.eager_checked,
            )
            if child.tracker is not None:
                # Own brake evidence: no inherited stability or answer (spacing is kept).
                child.tracker.stability = 0
                child.tracker.last_answer = None
                child.tracker.mark_fork()
            rows.append(child)
            prob.branches.append(child)
        if parent.tracker is not None:
            parent.tracker.mark_fork()

    def _maybe_prune(self, r: _Row) -> None:
        b = self._branch
        if b is None or b.prune_s is None:
            return
        if len(r.ids) - r.fork_len < b.prune_window:
            return
        cur = r.gc.current
        if cur is None or cur >= b.prune_s:
            return
        others = [
            x
            for x in r.prob.branches
            if x is not r and (not x.done or (x.result is not None and x.result["normalized"]))
        ]
        if not others:
            return
        own_reason, own_final = self._split(r)
        self._finish(
            r,
            stop="pruned",
            answer=None,
            answer_conf=None,
            own_reason=own_reason,
            own_final=own_final,
            prune_conf=cur,
        )

    # Ending branches and problems ---------------------------------------------------------

    def _split(self, r: _Row) -> tuple[int, int]:
        """Own reasoning and conclusion tokens: up to and after `</think>`."""
        n = len(r.ids)
        try:
            end = r.ids.index(self.think_close_id) + 1
        except ValueError:
            end = n
        return max(0, end - r.fork_len), n - max(end, r.fork_len)

    def _finish(
        self,
        r: _Row,
        *,
        stop: str,
        answer,
        answer_conf,
        own_reason: int,
        own_final: int,
        forced_tokens: int = 0,
        **extra,
    ) -> None:
        r.done = True
        r.charged = own_reason + own_final + forced_tokens + r.g_probe
        r.result = {
            "branch_id": r.branch_id,
            "parent_id": r.parent_id,
            "fork_len": r.fork_len,
            "fork_checkpoint": r.fork_checkpoint,
            "fork_rule": r.fork_rule,
            "stop_reason": stop,
            "answer": answer,
            "normalized": normalize_answer(answer),
            "answer_conf": answer_conf,
            "group_conf": r.gc.lowest,
            "own_group_conf": (
                r.own_gc.lowest if r.own_gc is not None and r.own_gc.full else r.gc.lowest
            ),
            "g_reason": own_reason,
            "g_probe": r.g_probe,
            "g_final": own_final + forced_tokens,
            "forced_tokens": forced_tokens,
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
        own_reason, own_final = self._split(r)
        box = last_boxed(r.detector.text)
        self._finish(
            r,
            stop="eos",
            answer=None if box is None else f"\\boxed{{{box}}}",
            answer_conf=None,
            own_reason=own_reason,
            own_final=own_final,
        )

    def _finish_budget(self, batch, rows, r: _Row, cap: str) -> None:
        """A cap was reached: last valid probe answer, else a forced answer (B.4)."""
        own_reason, own_final = self._split(r)
        if r.last_valid is not None:
            self._finish(
                r,
                stop="budget",
                answer=r.last_valid.answer,
                answer_conf=r.last_valid.conf_geo,
                own_reason=own_reason,
                own_final=own_final,
                cap=cap,
            )
            return
        i = rows.index(r)
        res, _ = self.prober.answer(batch, [i], [len(r.req.prompt_ids) + len(r.ids)], "forced")
        r.probe_prompt_tokens += res[0].prompt_tokens
        self._finish(
            r,
            stop="budget_forced",
            answer=res[0].answer,
            answer_conf=res[0].conf_geo,
            own_reason=own_reason,
            own_final=own_final,
            forced_tokens=res[0].tokens,
            cap=cap,
        )

    def _weight(self, b: dict[str, Any]) -> float:
        """Vote weight of a finished branch (B.4 Vote)."""
        if self._eager is not None:
            return 1.0  # EAGer-style: unweighted majority
        mode = self._branch.vote_weight if self._branch is not None else "group_conf"
        if mode == "uniform":
            return 1.0
        if mode == "probe_conf":
            c = b["answer_conf"]
            return 1.0 if c is None else float(c)  # a natural finish counts as certain
        g = b["own_group_conf"] if mode == "own_group_conf" else b["group_conf"]
        return 0.0 if g is None or math.isnan(g) else float(g)

    def _tie(self, b: dict[str, Any]) -> float:
        """Tie-break score of a finished branch: its group confidence for EAGer-style with
        `tie_break="group_conf"`, else 0 (ties go to the lowest branch id)."""
        if self._eager is None or self._eager.tie_break != "group_conf":
            return 0.0
        g = b["group_conf"]
        return 0.0 if g is None or math.isnan(g) else float(g)

    def _finish_problem(self, prob: _Problem) -> None:
        bs = [b.result for b in prob.branches]
        root = bs[0]
        ballots = [
            Ballot(b["branch_id"], b["answer"], b["normalized"], self._weight(b), self._tie(b))
            for b in bs
            if b["stop_reason"] != "pruned"
        ]
        v = vote(ballots)
        single = len(bs) == 1
        g_reason = sum(b["g_reason"] for b in bs)
        g_probe = sum(b["g_probe"] for b in bs)
        g_final = sum(b["g_final"] for b in bs)
        req = prob.req
        prob.result = {
            "problem_id": req.problem_id,
            "seed": req.seed,
            "sample_idx": req.sample_idx,
            "sample_seed": req.sample_seed,
            "prompt_tokens": len(req.prompt_ids),
            "stop_reason": root["stop_reason"] if single else "vote",
            "answer": root["answer"] if single else v.answer,
            "g_reason": g_reason,
            "g_probe": g_probe,
            "g_final": g_final,
            "total_generated": g_reason + g_probe + g_final,
            "probe_prompt_tokens": sum(b["probe_prompt_tokens"] for b in bs),
            "n_probes": sum(b["n_probes"] for b in bs),
            "gen_ids": root["gen_ids"],
            "text": root["text"],
            "entropy": root["entropy"],
            "conf": root["conf"],
            "checkpoints": root["checkpoints"],
            "recomputed_tokens": sum(b["recomputed_tokens"] for b in bs),
            "n_branches": len(bs),
            "n_pruned": sum(b["stop_reason"] == "pruned" for b in bs),
            "vote": {"margin": v.margin, "n_ballots": v.n_ballots, "weights": v.weights},
            "branches": bs,
        }
        if single and "stop_position" in root:
            prob.result["stop_position"] = root["stop_position"]
