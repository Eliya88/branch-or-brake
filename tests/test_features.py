"""P3 feature tables: targets, centered drift, label join."""

import numpy as np
import pytest

from bob.analysis.features import (
    add_targets,
    center_sums,
    centered_drift,
    checkpoint_rows,
    to_frame,
    trace_row,
)
from bob.signals.drift import drift


def _probe(ans):
    return {
        "answer": None if ans is None else f"\\boxed{{{ans}}}",
        "normalized": ans,
        "conf_geo": 0.9,
        "conf_min": 0.8,
        "hedge": False,
        "think_close": True,
        "answer_tokens": 2,
        "tokens": 3,
        "prompt_tokens": 7,
    }


def _trace():
    # Fine segments end at 40, 100, 128, 160, 200 (n_gen 200). Detector at 40, 100, 160.
    layers = [7, 14]
    rng = np.random.default_rng(0)
    bounds = np.array([40, 100, 128, 160, 200])
    counts = np.diff([0, *bounds])
    sums = rng.normal(size=(5, 2, 8)).astype(np.float32) + 3.0
    answers = {40: "1", 100: "2", 128: "2", 160: "2"}
    cps = []
    for i, p in enumerate([40, 100, 128, 160]):
        det = p != 128
        cps.append(
            {
                "checkpoint_idx": i,
                "position": p,
                "detected_at": p + 1 if det else p,
                "trigger": "paragraph" if det else "grid",
                "is_detector": det,
                "is_grid": p == 128,
                "segment_tokens": 10,
                "entropy": {"mean": 0.1, "max": 1.0, "p90": 0.5, "last": 0.2},
                "group_conf": 12.0,
                "drift": {"7": 0.1, "14": 0.2} if det else None,
                "probes": {"deer": _probe(answers[p])},
                "eat": 0.01,
            }
        )
    meta = {
        "problem_id": "train/x/1",
        "seed": 0,
        "sample_idx": 1,
        "gen_tokens": 200,
        "finished": True,
        "think_close_pos": 190,
        "layers": layers,
        "templates": ["deer"],
        "forced": None,
    }
    arrays = {"seg_sums": sums, "seg_counts": counts, "seg_bounds": bounds}
    return {"meta": meta, "checkpoints": cps}, arrays


def test_targets_over_detector_rows_only():
    rows = [
        {"is_detector": True, "deer_correct": False, "deer_normalized": "1"},
        {"is_detector": False, "deer_correct": True, "deer_normalized": "2"},
        {"is_detector": True, "deer_correct": True, "deer_normalized": "2"},
        {"is_detector": True, "deer_correct": True, "deer_normalized": "2"},
    ]
    add_targets(rows, ["deer"])
    assert [r["y1_deer"] for r in rows] == [False, None, True, True]
    assert [r["y2_deer"] for r in rows] == [True, None, False, None]


def test_y2_missing_when_both_probes_invalid():
    rows = [
        {"is_detector": True, "deer_correct": False, "deer_normalized": None, "deer_valid": False},
        {"is_detector": True, "deer_correct": False, "deer_normalized": "4", "deer_valid": False},
        {"is_detector": True, "deer_correct": False, "deer_normalized": "4", "deer_valid": True},
        {"is_detector": True, "deer_correct": False, "deer_normalized": None, "deer_valid": False},
    ]
    add_targets(rows, ["deer"])
    # invalid -> invalid (a hedged "4" counts as no answer), invalid -> valid, valid -> invalid
    assert [r["y2_deer"] for r in rows] == [None, True, True, None]


def test_y1_false_once_a_later_probe_is_wrong():
    rows = [
        {"is_detector": True, "deer_correct": c, "deer_normalized": a}
        for c, a in [(True, "5"), (False, "6"), (True, "5")]
    ]
    add_targets(rows, ["deer"])
    assert [r["y1_deer"] for r in rows] == [False, False, True]


def test_missing_label_makes_earlier_y1_unknown():
    rows = [
        {"is_detector": True, "deer_correct": True, "deer_normalized": "5"},
        {"is_detector": True, "deer_correct": None, "deer_normalized": "5"},
    ]
    add_targets(rows, ["deer"])
    assert [r["y1_deer"] for r in rows] == [None, None]


def test_centered_drift_matches_direct_computation():
    data, arrays = _trace()
    center = np.full((2, 8), 3.0)
    cd = centered_drift(data, arrays, center)
    s, c = arrays["seg_sums"], arrays["seg_counts"]
    seg1 = s[1] / c[1]  # 40..100
    seg2 = (s[2] + s[3]) / (c[2] + c[3])  # 100..160, merged over the grid point
    assert np.isnan(cd[7][40])
    assert cd[14][160] == pytest.approx(drift(seg2[1], seg1[1], center[1]))
    assert set(cd[7]) == {40, 100, 160}


def test_center_sums_weights_by_tokens():
    _, arrays = _trace()
    total, n = center_sums(arrays)
    assert n == 200
    assert total.shape == (2, 8)
    np.testing.assert_allclose(total, arrays["seg_sums"].sum(axis=0), rtol=1e-6)


def test_checkpoint_rows_join_labels_and_keep_grid_rows():
    data, arrays = _trace()
    labels = {("train/x/1", 0, 1, p, "deer"): p >= 100 for p in (40, 100, 128, 160)}
    rows = checkpoint_rows(data, arrays, labels, np.zeros((2, 8)))
    df = to_frame(rows)
    assert list(df.position) == [40, 100, 128, 160]
    assert list(df.deer_correct) == [0.0, 1.0, 1.0, 1.0]
    grid = df[df.position == 128].iloc[0]
    assert np.isnan(grid.drift_L7) and np.isnan(grid.cdrift_L7) and np.isnan(grid.y1_deer)
    assert list(df[df.is_detector].y1_deer) == [0.0, 1.0, 1.0]
    assert df.deer_valid.all()
    assert df.loc[1, "drift_L14"] == 0.2


def test_trace_row_reads_forced_label():
    data, _ = _trace()
    data["meta"] |= {"finished": False, "forced": _probe("3")}
    labels = {("train/x/1", 0, 1, 200, "forced"): True}
    row = trace_row(data, {"level": 5, "subject": "Algebra", "correct": False}, labels)
    assert row["forced_correct"] is True and row["level"] == 5 and row["n_detector"] == 3
