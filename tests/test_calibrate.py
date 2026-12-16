"""Brake calibration pieces: drift arms, EAT baseline, replay selectors, grid choice."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bob.analysis import calibrate as cal
from bob.analysis.objective2 import _ema
from bob.controller.baselines import EatParams, EatTracker
from bob.controller.policy import BrakeParams, SignalTracker
from bob.replay.replay import replay, replay_eat


def probe(ans: str | None, conf: float = 0.99, think_close: bool = False, tid: str = "deer"):
    return {
        "template_id": tid,
        "generated": "" if ans is None else ans + "}",
        "answer": None if ans is None else f"\\boxed{{{ans}}}",
        "normalized": ans,
        "conf_geo": None if ans is None else conf,
        "conf_min": None if ans is None else conf,
        "hedge": False,
        "think_close": think_close,
        "answer_tokens": 3,
        "tokens": 6,
        "prompt_tokens": 8,
    }


def rec(
    pos,
    ans,
    *,
    conf=0.99,
    drift=None,
    eat=1.0,
    det=True,
    grid=False,
    trig="paragraph",
    text="",
    think_close=False,
):
    p = probe(ans, conf, think_close)
    return {
        "position": pos,
        "detected_at": pos + 1,
        "is_detector": det,
        "is_grid": grid,
        "trigger": trig,
        "trigger_text": text,
        "eat": eat,
        "drift": drift,
        "probes": {"deer": p, "dynasor": {**p, "template_id": "dynasor"}},
    }


def meta(n_gen=1000, finished=True, think=900):
    return {
        "problem_id": "p",
        "seed": 0,
        "sample_idx": 0,
        "gen_tokens": n_gen,
        "finished": finished,
        "think_close_pos": think if finished else None,
        "text": "... \\boxed{7}",
        "forced": None if finished else probe("7", tid="forced"),
    }


# ---------------------------------------------------------------- controller


def test_drift_above_and_ema_arms():
    drifts = [0.5, 0.1, 0.9, 0.95, 0.2, 0.2]
    ema_ref, _ = _ema(np.asarray(drifts), 0.3)

    below = SignalTracker(BrakeParams(drift_delta=0.3))
    above = SignalTracker(BrakeParams(drift_delta=0.3, drift_above=True))
    ema = SignalTracker(BrakeParams(drift_delta=0.6, drift_above=True, drift_ema=True))
    got = {"below": [], "above": [], "ema": []}
    for i, d in enumerate(drifts):
        got["below"].append(below.update(i, i, d, None).drift_stall)
        got["above"].append(above.update(i, i, d, None).drift_stall)
        s = ema.update(i, i, d, None)
        got["ema"].append(s.drift_stall)
        assert s.drift_ema == pytest.approx(ema_ref[i])
    assert got["below"] == [0, 1, 0, 0, 1, 2]
    assert got["above"] == [1, 0, 1, 2, 0, 0]
    run = 0
    for i, x in enumerate(ema_ref):
        run = run + 1 if x > 0.6 else 0
        assert got["ema"][i] == run


def test_drift_none_and_nan_leave_counts():
    t = SignalTracker(BrakeParams(drift_delta=0.3, drift_above=True, drift_ema=True))
    assert t.update(0, 0, None, None).drift_ema is None
    assert t.update(1, 1, 0.5, None).drift_stall == 1
    s = t.update(2, 2, math.nan, None)
    assert s.drift_stall == 1 and s.drift_ema == 0.5


def test_eat_tracker_matches_west_ema_and_warmup():
    xs = np.asarray([1.0, 0.5, 0.8, 0.2, 0.21, 0.2, 0.2, 0.2])
    _, var = _ema(xs, 0.5)
    t = EatTracker(EatParams(alpha=0.5, delta=1e-3))
    assert t.warmup == 8
    stops = [t.update(x) for x in xs]
    assert t.var == pytest.approx(var[-1])
    assert stops[:-1] == [False] * 7
    assert stops[-1] == (var[-1] < 1e-3)

    flat = EatTracker(EatParams(alpha=0.5, delta=1e-6))
    assert [flat.update(0.3) for _ in range(9)] == [False] * 7 + [True, True]


# ---------------------------------------------------------------- replay


def test_replay_select_and_answer_position():
    cps = [
        rec(100, "3", conf=0.5),
        rec(128, "3", det=False, grid=True),
        rec(200, "7", conf=0.99, trig="transition", text="Wait"),
        rec(256, "7", det=False, grid=True),
        rec(300, "7", conf=0.99),
    ]
    p = BrakeParams(stability_k=2, lambda_c=0.95, use_drift=False, probe_spacing=0)
    r = replay(meta(), cps, p, None, 16384)
    assert (r["stop_reason"], r["answer_position"], r["answer_template"]) == ("brake", 300, "deer")
    assert r["n_probes"] == 3 and r["g_reason"] == 301

    deer = BrakeParams(
        stability_k=1, lambda_c=0.9, use_drift=False, probe_spacing=0, reads_think_close=True
    )
    r = replay(meta(), cps, deer, None, 16384, select=cal.is_wait)
    assert r["stop_reason"] == "eos" and r["n_probes"] == 1 and r["g_probe"] == 6
    cps[2]["probes"]["deer"]["think_close"] = True
    r = replay(meta(), cps, deer, None, 16384, select=cal.is_wait)
    assert (r["stop_reason"], r["answer_position"]) == ("brake", 200)

    dyn = BrakeParams(stability_k=2, lambda_c=0.0, use_drift=False, probe_spacing=0)
    r = replay(meta(), cps, dyn, None, 16384, select=cal.is_grid)
    assert (r["stop_reason"], r["answer_position"], r["n_probes"]) == ("eos", None, 2)


def test_replay_budget_answer_position():
    cps = [rec(100, "3", conf=0.1), rec(200, None), rec(300, "4", conf=0.1)]
    p = BrakeParams(use_drift=False, probe_spacing=0)
    r = replay(meta(finished=False), cps, p, None, 16384)
    assert (r["stop_reason"], r["answer_position"], r["answer_template"]) == ("budget", 300, "deer")
    r = replay(meta(finished=False), cps, None, None, 16384)
    assert (r["stop_reason"], r["answer_position"], r["answer_template"]) == (
        "budget_forced",
        1000,
        "forced",
    )


def test_replay_eat():
    cps = [rec(64 * i, "5", eat=0.3) for i in range(1, 12)]
    r = replay_eat(meta(), cps, EatParams(alpha=0.5, delta=1e-6))
    assert r["stop_reason"] == "eat" and r["answer_position"] == 64 * 8
    assert r["g_reason"] == 64 * 8 + 1 and r["g_probe"] == 0 and r["g_final"] == 3
    assert r["eat_prompt_tokens"] == 8 and r["probe_prompt_tokens"] == 8
    r = replay_eat(meta(), cps[:5], EatParams(alpha=0.5, delta=1e-6))
    assert r["stop_reason"] == "eos" and r["n_evals"] == 5
    assert r["eat_prompt_tokens"] == 5 and r["probe_prompt_tokens"] == 0


# ---------------------------------------------------------------- calibration


def make_trace(i: int, settle: int, right: bool) -> cal.Trace:
    """Detector checkpoints every 100 tokens, grid every 128. The answer settles at
    `settle` with high confidence. EOS at 2,000 tokens."""
    gold = "1" if right else "2"
    cps = []
    for pos in range(100, 2000, 100):
        ans = gold if pos >= settle else str(10 + pos)
        cps.append(
            rec(
                pos,
                ans,
                conf=0.999 if pos >= settle else 0.3,
                drift=0.01 * (pos % 7),
                eat=0.5 if pos < settle else 0.1,
            )
        )
    for pos in range(128, 2000, 128):
        ans = gold if pos >= settle else str(10 + pos)
        cps.append(rec(pos, ans, det=False, grid=True, eat=0.1))
    cps.sort(key=lambda r: r["position"])
    m = {**meta(n_gen=2000, think=1900), "problem_id": f"p{i}"}
    labels = {(r["position"], "deer"): r["probes"]["deer"]["normalized"] == "1" for r in cps}
    labels |= {(r["position"], "dynasor"): r["probes"]["deer"]["normalized"] == "1" for r in cps}
    return cal.Trace(m, cps, correct=True, labels=labels)


def test_calibrate_end_to_end():
    traces = [make_trace(i, settle=300 + 100 * (i % 5), right=True) for i in range(20)]
    report, frame = cal.calibrate(traces, max_new_tokens=16384)
    assert report["cot"]["accuracy"] == 1.0
    assert report["cot"]["mean_total_generated"] == 2000
    ours = [r for r in report["configs"] if r["method"] == "ours" and r["candidate"]]
    assert len(ours) == 24
    assert all(
        sum(c["candidate"] for c in report["configs"] if c["method"] == m) <= 24
        for m in ("ours", "deer", "dynasor", "eat")
    )
    ch = report["chosen"]["ours"]
    assert ch["feasible"]
    best = next(r for r in ours if r["name"] == ch["config"])
    assert best["accuracy"] >= report["accuracy_floor"]
    assert best["mean_total_generated"] == min(
        r["mean_total_generated"] for r in ours if r["accuracy"] >= report["accuracy_floor"]
    )
    assert best["mean_total_generated"] < 2000
    n_cfg = len(report["configs"]) + 1
    assert len(frame) == 20 * n_cfg


def test_choose_infeasible_reports_most_accurate():
    res = [
        {
            "method": "x",
            "name": "a",
            "candidate": True,
            "accuracy": 0.8,
            "mean_total_generated": 10,
        },
        {
            "method": "x",
            "name": "b",
            "candidate": True,
            "accuracy": 0.9,
            "mean_total_generated": 50,
        },
        {
            "method": "x",
            "name": "c",
            "candidate": False,
            "accuracy": 0.99,
            "mean_total_generated": 5,
        },
    ]
    assert cal.choose(res, floor=0.95)["x"] == {"config": "b", "feasible": False, "n_feasible": 0}
    assert cal.choose(res, floor=0.75)["x"]["config"] == "a"


def test_false_brake_rate_follows_spec():
    """Braked wrong while CoT was right, over all traces. Wrong early stops on traces CoT
    also got wrong are not false brakes."""

    def row(stop, ok):
        return {
            "stop_reason": stop,
            "correct": ok,
            "total_generated": 100,
            "g_reason": 90,
            "g_probe": 10,
            "g_final": 0,
            "n_probes": 1,
            "probe_prompt_tokens": 5,
            "eat_prompt_tokens": 0,
            "total_processed": 105,
        }

    cot = [row("eos", True), row("eos", True), row("eos", False), row("eos", False)]
    pol = [row("brake", False), row("eos", True), row("brake", False), row("eos", False)]
    s = cal.summarize(pol, cot, cap=1000)
    assert s["false_brakes"] == 1 and s["false_brake_rate"] == 0.25
    assert s["wrong_among_early_stops"] == 1.0
    assert s["harm_vs_cot"] == 1
    assert s["mean_total_processed"] == 105
