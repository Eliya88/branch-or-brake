"""Row 6a: the label-free grid, the sweep's task layout, memory guard and result files."""

import json
import math
import random
from dataclasses import asdict, replace

import numpy as np
import pytest

from bob.analysis.branch_grid import (
    BRAKE_PICK,
    EAGER_M,
    band_diagnostics,
    build_grid,
    fire_rate,
    load_config,
    probed_checkpoints,
    theta_for_rate,
    uncertain,
)
from bob.analysis.branch_sweep_report import revote, same_weights, summarize_config
from bob.branching.groupconf import GroupConfidence
from bob.branching.stats import lowest_group_conf, segment_stat
from bob.controller.policy import (
    Action,
    BranchParams,
    BudgetState,
    ProbeView,
    SignalState,
    TreeState,
    decide,
)
from bob.orchestration.branch_sweep import (
    CACHED_TOKEN_CAP,
    check_memory,
    sanitize,
    split_arrays,
    task_split,
)
from bob.orchestration.registry import load_registry_entry


def test_segment_stat():
    v = [0.0, 1.0, 2.0, 3.0]
    assert segment_stat(v, "mean") == 1.5
    assert segment_stat(v, "max") == 3.0
    assert segment_stat(v, "p90") == pytest.approx(np.quantile(v, 0.9))
    assert segment_stat(v, "last", last_w=2) == 2.5
    assert math.isnan(segment_stat([], "mean"))
    with pytest.raises(ValueError):
        segment_stat(v, "median")


@pytest.mark.parametrize("n,window", [(0, 4), (3, 4), (4, 4), (50, 7), (200, 16)])
def test_lowest_group_conf_matches_streaming(n, window):
    rng = np.random.default_rng(n)
    conf = rng.uniform(0, 20, n)
    gc = GroupConfidence(window)
    for c in conf:
        gc.push(float(c))
    got = lowest_group_conf(conf, window)
    if n == 0:
        assert math.isnan(got) and math.isnan(gc.lowest)
    else:
        assert got == pytest.approx(gc.lowest)


def test_uncertain_matches_the_branch_gate():
    rng = random.Random(0)
    branch = BranchParams(tau_h=-1.0, lambda_low=0.9, r_min=0)
    tree = TreeState(active=1, total=1, probes_since_fork=None)
    for _ in range(500):
        k = rng.randint(0, 4)
        conf = rng.choice([None, rng.random(), 0.95, 0.999])
        tc = rng.random() < 0.5
        view = ProbeView(normalized="1", valid=conf is not None, conf=conf, think_close=tc)
        state = SignalState(1, 1, True, view, k, None, 0, seg_entropy=0.0)
        d = decide(state, BudgetState(0), BRAKE_PICK, branch, tree)
        if d.action is Action.BRAKE:
            continue
        assert (d.action is Action.BRANCH) == uncertain(k, conf, BRAKE_PICK.stability_k, 0.9)


def _probe(answer, conf, think_close=True):
    return {
        "template_id": "deer",
        "generated": answer,
        "answer": None if answer is None else f"\\boxed{{{answer}}}",
        "normalized": answer,
        "conf_geo": conf,
        "conf_min": conf,
        "hedge": False,
        "think_close": think_close,
        "answer_tokens": 3,
        "tokens": 6,
        "prompt_tokens": 7,
    }


def _rec(pos, answer, conf, detector=True):
    return {
        "position": pos,
        "detected_at": pos + 2,
        "is_detector": detector,
        "probes": {"deer": _probe(answer, conf)},
    }


def test_probed_checkpoints_follow_spacing_and_stop_at_the_brake():
    entropy = np.arange(1000, dtype=np.float64)
    records = [
        _rec(100, "1", 0.5),  # skipped: spacing 128 not reached
        _rec(150, "1", 0.5),  # probed, k = 1
        _rec(200, "2", 0.5, detector=False),  # grid record, ignored
        _rec(300, "2", 0.999),  # probed, k = 1 (answer changed)
        _rec(450, "2", 0.999),  # probed, k = 2, confident, think_close: brake
        _rec(600, "2", 0.999),
    ]
    pts = probed_checkpoints(records, entropy, BRAKE_PICK)
    assert [p["position"] for p in pts] == [150, 300]
    assert pts[0]["h"] == pytest.approx(entropy[100:150].mean())  # since the last detector cp
    assert pts[1]["h"] == pytest.approx(entropy[150:300].mean())
    assert [p["stability"] for p in pts] == [1, 1]
    assert [p["probe_idx"] for p in pts] == [1, 2]
    assert pts[1]["conf"] == 0.999


def test_band_diagnostics_counts_first_probe_and_root_cooldown():
    pt = lambda idx, h, k=0: {
        "position": 100 * idx,
        "h": h,
        "stability": k,
        "conf": 0.5,
        "probe_idx": idx,
    }
    traces = [
        [pt(1, 1.0), pt(2, 0.1)],  # fires at the first probe only
        [pt(1, 0.1), pt(2, 1.0), pt(3, 1.0)],  # fires at probes 2 and 3
        [pt(1, 0.1)],  # never
        [],
    ]
    d = band_diagnostics(traces, {"q": 0.5})
    assert d["n_traces"] == 4
    q = d["q"]
    assert q["fire_rate_per_trace"] == 3 / 4
    assert q["frac_traces_fired"] == 2 / 4
    assert q["frac_fired_at_first_probe"] == 1 / 4
    assert q["median_first_fire_position"] == 150
    assert q["root_cooldown_fire_rate_per_trace"] == 2 / 4  # probes >= cooldown (2)
    assert q["root_cooldown_frac_traces_fired"] == 1 / 4


def test_theta_for_rate_matches_the_count():
    rng = np.random.default_rng(0)
    pooled = rng.exponential(0.3, 10_000)
    n_traces = 10
    for rate in (0.5, 3.0, 25.0):
        theta = theta_for_rate(pooled, n_traces, rate)
        assert (pooled >= theta).sum() == round(rate * n_traces)
    assert (pooled >= theta_for_rate(pooled, n_traces, 0.0)).sum() == 0


def _points(n=400, seed=0):
    rng = random.Random(seed)
    return [
        {
            "position": i,
            "h": rng.uniform(0, 2),
            "stability": rng.randint(0, 3),
            "conf": rng.choice([None, rng.random(), 0.95]),
            "probe_idx": 1 + i % 5,
        }
        for i in range(n)
    ]


def test_build_grid_shape_and_rate_matching():
    pts = _points()
    pooled = np.random.default_rng(1).exponential(0.4, 50_000)
    lowest = np.linspace(5, 15, 101)
    grid = build_grid(pts, pooled, lowest, n_traces=20)
    tau = grid["tau_h"]
    assert tau["q50"] < tau["q75"] < tau["q90"]
    rate = grid["fire_rate_per_trace"]
    assert rate["q50"] > rate["q75"] > rate["q90"] > 0
    assert grid["root_cooldown"] is True
    # Rates count only probes the root cooldown allows (from the cooldown-th probe on).
    assert rate["q75"] == fire_rate(pts, 20, tau["q75"], 0.9, 2)
    assert rate["q75"] < fire_rate(pts, 20, tau["q75"], 0.9)
    for name, theta in grid["eager_theta"].items():
        assert (pooled >= theta).sum() == round(rate[name] * 20)
    assert grid["prune_s"] == pytest.approx(6.0)
    names = [c["name"] for c in grid["configs"]]
    check = grid["lambda_low_check"]
    third = "bob_tq90_l0.9" if check["replaced_by_tq90"] else "bob_tq75_l0.99"
    assert third in names
    assert check["replaced_by_tq90"] == (
        check["fire_rate_q75_l0.99"] < check["fire_rate_q75_l0.9"] * 1.15
    )
    pass1 = [c for c in grid["configs"] if "pass" not in c]
    assert sum(c["method"] == "bob" for c in pass1) == 4
    assert sum(c["method"] == "eager" for c in pass1) == 4
    assert grid["configs"][:8] == pass1  # pass 1 keeps its array tasks
    pass2 = grid["configs"][8:]
    assert [c["name"] for c in pass2] == ["bob_tq90_l0.9_prune", "bob_tq90_l0.9_prune_cap3"]
    for c in pass2:
        b = c["branch"]
        assert c["pass"] == 2 and c["method"] == "bob"
        assert b["tau_h"] == tau["q90"] and b["prune_s"] == grid["prune_s"]
        assert b["lambda_low"] == 0.9 and b["root_cooldown"]
    assert [c["branch"]["max_total_branches"] for c in pass2] == [6, 3]
    assert len(set(names)) == 10
    for c in grid["configs"]:
        b, e = load_config(c)
        if c["method"] == "bob":
            assert e is None and b.lambda_low <= BRAKE_PICK.lambda_c and b.root_cooldown
        else:
            assert b is None and e.max_sequences == EAGER_M
    prune = [c for c in grid["configs"] if "_prune" in c["name"]]
    assert prune[0]["branch"]["prune_s"] == grid["prune_s"]
    json.dumps(grid, allow_nan=False)


def test_task_split_covers_every_pair():
    pairs = [task_split(t, 8, 2) for t in range(16)]
    assert sorted(pairs) == [(c, s) for c in range(8) for s in range(2)]
    with pytest.raises(ValueError):
        task_split(16, 8, 2)


def test_memory_guard():
    bob = {"name": "b", "branch": BranchParams().__dict__, "eager": None}
    eager = {"name": "e", "branch": None, "eager": {"theta": 1.0, "max_sequences": EAGER_M}}
    for entry in (bob, eager):
        check_memory(entry, 500, 16_384, 60, CACHED_TOKEN_CAP, slack=512)
    big = {"name": "e8", "branch": None, "eager": {"theta": 1.0, "max_sequences": 8}}
    with pytest.raises(SystemExit):
        check_memory(big, 300, 16_384, 60, CACHED_TOKEN_CAP)
    with pytest.raises(SystemExit):  # the growth slack counts
        check_memory(eager, 300, 16_384, 60, 4 * (300 + 16_384) + 60, slack=512)


def test_split_arrays_and_sanitize():
    branch = {
        "branch_id": 0,
        "gen_ids": [1, 2, 3],
        "entropy": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "conf": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "group_conf": math.nan,
        "checkpoints": [{"drift": math.nan, "probe": None}],
        "answer": "\\boxed{2}",
    }
    res = {
        "problem_id": "p",
        "seed": 0,
        "sample_idx": 0,
        "gen_ids": [1, 2, 3],
        "entropy": branch["entropy"],
        "conf": branch["conf"],
        "text": "abc",
        "checkpoints": branch["checkpoints"],
        "total_generated": np.int64(3),
        "branches": [branch],
    }
    light, arrays = split_arrays(res)
    assert set(arrays) == {"b0_gen_ids", "b0_entropy", "b0_conf"}
    assert arrays["b0_gen_ids"].dtype == np.int32
    assert "gen_ids" in res["branches"][0]  # the engine's result is not changed
    for k in ("gen_ids", "entropy", "conf", "text", "checkpoints"):
        assert k not in light
    clean = sanitize(light)
    json.dumps(clean, allow_nan=False)
    assert clean["branches"][0]["group_conf"] is None
    assert clean["total_generated"] == 3


def test_summarize_config():
    rows = [
        {
            "level": 4 + i % 2,
            "correct": i % 3 != 0,
            "any_branch_correct": True,
            "total_generated": 1000 * (i + 1),
            "probe_prompt_tokens": 10,
            "g_reason": 900,
            "g_probe": 50,
            "g_final": 50,
            "n_branches": 1 + i % 3,
            "n_pruned": 0,
            "vote_margin": 1.0,
            "stop_reason": "vote",
            "branches": [
                {
                    "branch_id": 0,
                    "stop_reason": "budget",
                    "cap": "problem" if i == 0 else None,
                    "answer": "\\boxed{1}",
                    "normalized": "1",
                    "correct": True,
                    "group_conf": 5.0,
                    "own_group_conf": 5.0,
                }
            ],
        }
        for i in range(6)
    ]
    s = summarize_config(rows, n_expected=6, cap=32_768)
    assert s["n_problem_cap_stops"] == 1 and s["max_over_problem_cap"] == 0
    assert s["n_multi_ballot"] == 0 and s["same_group_conf_rate"] is None
    assert s["accuracy_own_group_conf_vote"] == 1.0
    assert s["accuracy_group_conf_vote"] == 1.0
    assert s["complete"] and s["accuracy"] == pytest.approx(4 / 6)
    assert s["branched_rate"] == pytest.approx(4 / 6)
    assert s["mean_total_processed"] == pytest.approx(3510)
    assert set(s["accuracy_by_level"]) == {"4", "5"}


def test_registry_entry():
    cfg = load_registry_entry("row6a-branch-sweep")
    assert cfg.dataset.name == "pilot" and cfg.dataset.levels == (4, 5)
    assert cfg.dataset.limit == 40 and cfg.sampling.n_samples == 1


def _branch(bid, norm, correct, gc, own, stop="eos"):
    return {
        "branch_id": bid,
        "answer": None if norm is None else f"\\boxed{{{norm}}}",
        "normalized": norm,
        "correct": correct,
        "group_conf": gc,
        "own_group_conf": own,
        "stop_reason": stop,
    }


def test_revote_and_same_weights():
    # Shared prefix trough: every group_conf is 3.0, so the vote is a plain majority ("2").
    # Own windows favour the lone correct branch.
    r = {
        "branches": [
            _branch(0, "1", True, 3.0, 9.0),
            _branch(1, "2", False, 3.0, 2.0),
            _branch(2, "2", False, 3.0, 2.5),
            _branch(3, "1", True, 3.0, 99.0, stop="pruned"),  # pruned: no vote
        ]
    }
    assert same_weights(r) is True
    assert same_weights(r, "own_group_conf") is False
    assert revote(r, "group_conf") is False
    assert revote(r, "own_group_conf") is True
    assert same_weights({"branches": [_branch(0, "1", True, 1.0, 1.0)]}) is None
    # Same normalized answer, graded differently: the lowest-id ballot is the reported one.
    split = {"branches": [_branch(0, "1", False, 1.0, 1.0), _branch(1, "1", True, 1.0, 1.0)]}
    assert revote(split, "group_conf") is False
    split["branches"][0]["group_conf"] = 0.0  # weight 0 is not counted
    assert revote(split, "group_conf") is True
    assert revote({"branches": [_branch(0, None, False, 1.0, 1.0)]}, "group_conf") is False


def test_freeze1_branch_pick_matches_cap3_defaults():
    from bob.analysis.branch_grid import BRANCH_PICK, EAGER_PICK, PASS2_TOTAL_CAP

    b = BRANCH_PICK
    assert b.max_total_branches == PASS2_TOTAL_CAP and b.root_cooldown and b.prune_s
    assert (b.lambda_low, b.b_max, b.n_new, b.cooldown, b.r_min) == (0.9, 3, 2, 2, 2048)
    assert b.vote_weight == "group_conf" and b.lambda_low <= BRAKE_PICK.lambda_c
    assert EAGER_PICK.max_sequences == EAGER_M
    assert EAGER_PICK.max_concurrent is None and EAGER_PICK.tie_break == "branch_id"


def test_freeze1_aime_rule_fits_memory():
    from bob.analysis.branch_grid import (
        BRANCH_PICK,
        BRANCH_PICK_AIME,
        EAGER_PICK,
        EAGER_PICK_AIME,
    )

    assert BRANCH_PICK_AIME == replace(BRANCH_PICK, b_max=2)
    assert BRANCH_PICK_AIME.max_total_branches == 3
    assert (EAGER_PICK_AIME.max_concurrent, EAGER_PICK_AIME.max_sequences) == (2, 3)
    assert EAGER_PICK_AIME.theta == EAGER_PICK.theta
    assert EAGER_PICK_AIME.tie_break == "group_conf"
    for b, e, max_new in (
        (BRANCH_PICK_AIME, EAGER_PICK_AIME, 32_768),
        (BRANCH_PICK, EAGER_PICK, 16_384),
    ):
        for entry in (
            {"name": "b", "branch": asdict(b), "eager": None},
            {"name": "e", "branch": None, "eager": asdict(e)},
        ):
            check_memory(entry, 400, max_new, 60, CACHED_TOKEN_CAP, slack=512)
    with pytest.raises(SystemExit):  # the MATH-500 picks would not fit at the AIME cap
        check_memory(
            {"name": "b", "branch": asdict(BRANCH_PICK), "eager": None},
            400,
            32_768,
            60,
            CACHED_TOKEN_CAP,
            slack=512,
        )


def test_frozen_entries():
    from bob.analysis.branch_grid import BRANCH_PICK_AIME, EAGER_PICK, load_config
    from bob.orchestration.branch_sweep import (
        FROZEN_METHODS,
        frozen_entry,
        max_rows_per_problem,
    )

    aime = load_registry_entry("p5-aime-s1")
    assert aime.dataset.name == "aime" and aime.sampling.seeds == (1,)
    assert aime.sampling.max_new_tokens == 32_768 and aime.sampling.n_samples == 1
    b = frozen_entry("bob", "aime")
    frozen_branch = {k: v for k, v in asdict(BRANCH_PICK_AIME).items() if k != "probe_gate"}
    assert b["branch"] == frozen_branch and max_rows_per_problem(b) == 2
    e = frozen_entry("eager", "aime")
    assert max_rows_per_problem(e) == 2 and e["eager"]["max_sequences"] == 3
    assert frozen_entry("eager", "math500")["eager"] == asdict(EAGER_PICK)
    assert max_rows_per_problem(frozen_entry("bob", "math500")) == 3
    assert "probe_gate" not in frozen_entry("bob", "aime")["branch"]
    ent = frozen_entry("bob_entropy", "aime")
    assert ent["name"] == "bob_entropy" and ent["method"] == "bob"
    assert ent["branch"] == {**b["branch"], "probe_gate": False}
    for dataset in ("aime", "math500"):
        base = frozen_entry("bob", dataset)["branch"]
        nop = frozen_entry("bob_noprune", dataset)
        assert nop["name"] == "bob_noprune" and nop["method"] == "bob"
        assert nop["branch"] == {**base, "prune_s": None, "vote_weight": "uniform"}
        assert base["prune_s"] is not None and base["vote_weight"] == "group_conf"
        params, eager = load_config(nop)
        assert params.prune_s is None and params.vote_weight == "uniform" and params.probe_gate
        assert eager is None
    assert max_rows_per_problem(frozen_entry("brake", "aime")) == 1
    for m in FROZEN_METHODS:
        check_memory(frozen_entry(m, "aime"), 400, 32_768, 60, CACHED_TOKEN_CAP, slack=512)
        check_memory(frozen_entry(m, "math500"), 800, 16_384, 60, CACHED_TOKEN_CAP, slack=512)
    with pytest.raises(ValueError):
        frozen_entry("dynasor", "aime")
