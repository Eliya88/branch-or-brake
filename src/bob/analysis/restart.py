"""FREEZE-2: replay of Brake + Restart, independent braked samples until two agree.

    python -m bob.analysis.restart --run p7-contests-gen [--workers 8]

The rule (docs/freeze2.md). Draw independent samples one at a time, each stopped by the
FREEZE-1 brake. Abandon a sample at `cap` generated tokens (reasoning, probes and
conclusion). Stop when `agree` samples give the same normalized answer, or after `n_max`
samples. Return the most frequent answer, a tie goes to the answer of the shortest tied
sample. If no sample gave an answer, return the first sample's last valid probe answer
before the cap.

The samples are independent, so replaying the rule on logged traces gives what an online run
of the same samples would give, as for the brake alone. Every number is the mean over all
orders of a problem's samples (at most `MAX_ORDERS` random ones), so the log order does not
matter.

Comparators on the same samples: one braked sample, Majority@N over full CoT traces
(`p4_replay.majority_at_n`, linear interpolation in tokens between values of N), and the
same rule on full CoT traces, which isolates what the brake adds.

Needs annotated traces and probe labels (`annotate_run`, then `p2_audit`). Output:
`<run>/main/analysis/restart.json` and `restart_samples.parquet`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from bob.analysis.branch_grid import BRAKE_PICK
from bob.analysis.calibrate import KEY, Trace, answer_correct, load_traces
from bob.analysis.p4_replay import majority_at_n
from bob.analysis.p5_report import N_RESAMPLES, paired_bootstrap
from bob.controller.policy import BrakeParams, probe_cost
from bob.grading.extract import last_boxed, normalize_answer
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry
from bob.replay.replay import is_detector, replay
from bob.signals.probe_result import ProbeResult

MAX_ORDERS = 2_000


@dataclass(frozen=True)
class RestartParams:
    n_max: int = 4
    agree: int = 2
    cap: int = 12_000


RESTART_PICK = RestartParams()  # FREEZE-2


@dataclass(frozen=True)
class Sample:
    """One finished trace. `fallback` is the grade of its last valid probe answer before the
    cap, None if it has none."""

    answer: str | None
    correct: bool
    tokens: int
    fallback: bool | None = None


def restart(samples: Sequence[Sample], p: RestartParams = RESTART_PICK) -> tuple[bool, int, int]:
    """(correct, tokens, samples drawn) of the rule on samples in the order drawn."""
    votes: Counter[str] = Counter()
    kept: list[Sample] = []
    tokens = drawn = 0
    for s in samples[: p.n_max]:
        drawn += 1
        if s.tokens > p.cap:
            tokens += p.cap
            continue
        tokens += s.tokens
        if not s.answer:
            continue
        kept.append(s)
        votes[s.answer] += 1
        if votes[s.answer] >= p.agree:
            break
    if not votes:
        return bool(samples[0].fallback), tokens, drawn
    top = max(votes.values())
    winner = min((s for s in kept if votes[s.answer] == top), key=lambda s: s.tokens)
    return bool(winner.correct), tokens, drawn


def orders(k: int, n: int, seed: int = 0) -> list[tuple[int, ...]]:
    """Every ordered choice of min(n, k) of k samples, or MAX_ORDERS random ones."""
    n = min(n, k)
    if math.perm(k, n) <= MAX_ORDERS:
        return list(itertools.permutations(range(k), n))
    rng = np.random.default_rng(seed)
    return [tuple(rng.permutation(k)[:n]) for _ in range(MAX_ORDERS)]


def restart_table(
    by_problem: dict[str, list[Sample]], p: RestartParams = RESTART_PICK
) -> pd.DataFrame:
    rows = {}
    for pid, ss in by_problem.items():
        r = np.array([restart([ss[i] for i in o], p) for o in orders(len(ss), p.n_max)], float)
        rows[pid] = r.mean(0)
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.columns = ["correct", "total_generated", "samples_drawn"]
    return df


def last_probe_before(tr: Trace, params: BrakeParams, cap: int) -> bool | None:
    """Grade of the last valid scheduled probe whose cost keeps the sample within `cap`."""
    last = used = 0
    out = None
    for rec in tr.records:
        if not is_detector(rec) or rec["position"] - last < params.probe_spacing:
            continue
        last = rec["position"]
        pr = ProbeResult(**rec["probes"][params.template_id])
        used += probe_cost(pr, params)
        if rec["detected_at"] + used > cap:
            break
        if pr.is_valid():
            out = bool(tr.labels[(last, params.template_id)])
    return out


def braked_sample(tr: Trace, max_new_tokens: int, cap: int) -> tuple[Sample, dict[str, Any]]:
    res = replay(tr.meta, tr.records, BRAKE_PICK, drift_layer=None, max_new_tokens=max_new_tokens)
    s = Sample(
        normalize_answer(res["answer"]),
        answer_correct(tr, res),
        res["total_generated"],
        last_probe_before(tr, BRAKE_PICK, cap),
    )
    return s, res


def cot_sample(tr: Trace, fallback: bool | None = None) -> Sample:
    """The full trace. One that hit the length limit gives no answer, as in Majority@N."""
    if not tr.meta["finished"]:
        return Sample(None, False, tr.meta["gen_tokens"], fallback)
    answer = normalize_answer(last_boxed(tr.meta["text"]))
    return Sample(answer, bool(tr.correct), tr.meta["gen_tokens"], fallback)


def equal_token_bootstrap(
    a: pd.DataFrame, majority: dict[int, pd.DataFrame], n_resamples: int, seed: int = 0
) -> dict[str, Any]:
    """Accuracy of `a` minus Majority@N interpolated at `a`'s mean tokens. The interpolation
    is redone in every resample of the problems."""
    ids = sorted(a.index)
    ns = sorted(majority)
    acc = np.stack([majority[n].loc[ids, "correct"].to_numpy(float) for n in ns], 1)
    tok = np.stack([majority[n].loc[ids, "total_generated"].to_numpy(float) for n in ns], 1)
    a_acc = a.loc[ids, "correct"].to_numpy(float)
    a_tok = a.loc[ids, "total_generated"].to_numpy(float)

    def diff(i) -> float:
        return a_acc[i].mean() - np.interp(a_tok[i].mean(), tok[i].mean(0), acc[i].mean(0))

    rng = np.random.default_rng(seed)
    boot = np.array([diff(rng.integers(0, len(ids), len(ids))) for _ in range(n_resamples)])
    every = np.arange(len(ids))
    mean_tok = tok.mean(0)
    return {
        "n_problems": len(ids),
        "d_accuracy": float(diff(every)),
        "d_accuracy_ci95": [float(q) for q in np.quantile(boot, [0.025, 0.975])],
        "equivalent_n": float(np.interp(a_tok.mean(), mean_tok, ns)),
        "inside_range": bool(mean_tok[0] <= a_tok.mean() <= mean_tok[-1]),
    }


def analyse(
    braked: dict[str, list[Sample]],
    cot: dict[str, list[Sample]],
    majority: dict[int, pd.DataFrame],
    p: RestartParams = RESTART_PICK,
    n_resamples: int = N_RESAMPLES,
) -> dict[str, Any]:
    one = RestartParams(n_max=1, agree=1, cap=10**9)
    rule, brake = restart_table(braked, p), restart_table(braked, one)
    rule_cot = restart_table(cot, p)
    c1 = paired_bootstrap(rule, brake, n_resamples)
    c2 = equal_token_bootstrap(rule, majority, n_resamples)
    ok1, ok2 = c1["d_accuracy_ci95"][0] > 0, c2["d_accuracy_ci95"][0] > 0
    base = float(majority[1].total_generated.mean())
    return {
        "rule": asdict(p),
        "table": {
            name: {
                "accuracy": float(t.correct.mean()),
                "tokens": float(t.total_generated.mean()),
                "tokens_vs_cot": float(t.total_generated.mean() / base),
            }
            for name, t in {
                "restart": rule,
                "brake": brake,
                "restart_on_cot": rule_cot,
                **{f"majority@{n}": t for n, t in majority.items()},
            }.items()
        },
        "samples_drawn": float(rule.samples_drawn.mean()),
        "H4a_vs_brake": c1,
        "H4b_vs_majority_equal_tokens": c2,
        "H4_supported": bool(ok1 and ok2),
        "secondary": {
            "vs_cot": paired_bootstrap(rule, majority[1], n_resamples),
            "vs_same_rule_on_cot": paired_bootstrap(rule, rule_cot, n_resamples),
            "brake_vs_cot": paired_bootstrap(brake, majority[1], n_resamples),
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.run)
    root = run_root(cfg, args.tag)
    p, max_new = RESTART_PICK, cfg.sampling.max_new_tokens
    braked: dict[str, list[Sample]] = {}
    cot: dict[str, list[Sample]] = {}
    rows = []
    for tr in load_traces(root, None, 18, workers=args.workers):
        pid = tr.meta["problem_id"]
        s, res = braked_sample(tr, max_new, p.cap)
        c = cot_sample(tr, s.fallback)
        braked.setdefault(pid, []).append(s)
        cot.setdefault(pid, []).append(c)
        rows.append(
            {k: tr.meta[k] for k in KEY}
            | asdict(s)
            | {"stop_reason": res["stop_reason"], "cot_answer": c.answer}
            | {"cot_correct": c.correct, "cot_tokens": c.tokens}
        )
    keys = {tuple(r[k] for k in KEY) for r in rows}
    logged = [
        s
        for d in sorted(root.glob("shard-*"))
        for s in runinfo.read_jsonl(d / "samples.jsonl")
        if tuple(s[k] for k in KEY) in keys
    ]
    k = min(len(v) for v in braked.values())
    majority = majority_at_n(logged, range(1, k + 1))
    report = {"run_id": cfg.run_id, "n_problems": len(braked), "n_samples": len(rows)}
    report |= analyse(braked, cot, majority, p, args.resamples)
    groups = sorted({pid.split("/")[0] for pid in braked}) if cfg.dataset.name == "contests" else []
    report["by_contest"] = {
        g: analyse(
            {q: v for q, v in braked.items() if q.startswith(g + "/")},
            {q: v for q, v in cot.items() if q.startswith(g + "/")},
            {n: t[t.index.str.startswith(g + "/")] for n, t in majority.items()},
            p,
            args.resamples // 10,
        )["table"]
        for g in groups
    }
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / "restart_samples.parquet", index=False)
    runinfo.write_json(out / "restart.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
