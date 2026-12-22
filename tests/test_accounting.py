"""Token accounting and GPU-hours."""

import pytest

from bob.analysis.accounting import gpu_time, online_tokens, replay_tokens


def _s(n, reason, probe, prompt, acc=1.0, **kw):
    return {
        "n": n,
        "accuracy": acc,
        "mean_g_reason": reason,
        "mean_g_probe": probe,
        "mean_g_final": 0,
        "mean_total_generated": reason + probe,
        "mean_total_processed": reason + probe + prompt,
        **kw,
    }


def test_online_tokens_weight_by_results():
    a = {"run_id": "r1", "methods": {"bob": _s(1, 90, 10, 5, 1.0, complete=True)}}
    b = {"run_id": "r2", "methods": {"bob": _s(3, 190, 10, 5, 0.0, complete=True)}}
    r = online_tokens([a, b])["bob"]
    assert r["n"] == 4 and r["runs"] == ["r1", "r2"] and r["accuracy"] == 0.25
    assert r["mean_total_generated"] == 175 and r["mean_total_processed"] == 180
    assert r["probe_overhead"] == pytest.approx(10 / 175)
    b["methods"]["bob"]["complete"] = False
    with pytest.raises(ValueError):
        online_tokens([a, b])


def test_replay_tokens_keep_frozen_configs():
    c = [
        {"method": "ours", "name": n, "frozen": f, **_s(2, 90, 10, 0)}
        for n, f in (("x", True), ("y", False))
    ]
    r = replay_tokens({"run_id": "r", "cot": _s(2, 200, 0, 0), "configs": c})
    assert set(r) == {"cot", "ours"} and r["ours"]["config"] == "x"
    assert r["cot"]["probe_overhead"] == 0


def test_gpu_time_counts_sessions_and_flags_open_ones():
    g = [{"name": "RTX"}]
    m1 = {"sessions": [{"started_unix": 0, "ended_unix": 7200, "wall_s": 3600, "gpus": g}]}
    m2 = {"sessions": [{"started_unix": 0, "gen_wall_s": 3600, "gpus": g}]}
    r = gpu_time([m1, m2])
    assert r["gpu_hours"] == 3 and r["decode_hours"] == 2
    assert r["n_open_sessions"] == 1 and r["n_shards"] == 2 and r["gpus"] == ["RTX"]
    annot = gpu_time([{"sessions": [{"started_unix": 0, "ended_unix": 3600}]}])
    assert annot["gpu_hours"] == 1 and annot["decode_hours"] is None
