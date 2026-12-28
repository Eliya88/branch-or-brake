"""The released logs reproduce the released main table, and contain no generated text."""

import json

import pandas as pd
import pytest

from bob.analysis.release import write_csv
from bob.analysis.reproduce import (
    COT,
    EXPECTED,
    ONLINE,
    RELEASED,
    REPLAY,
    RESTART,
    TRANSFER,
    cot_samples,
    diff,
    load,
    markdown,
    reproduce,
)


@pytest.fixture(scope="module")
def data():
    return load()


@pytest.fixture(scope="module")
def result(data):
    return json.loads(json.dumps(reproduce(data)))


def test_released_logs_reproduce_the_main_table(result):
    expected = json.loads((RELEASED / EXPECTED).read_text(encoding="utf-8"))
    assert diff(result, expected) == []


def test_every_sample_is_released_once(data):
    cot = data[COT]
    assert cot.groupby("benchmark").size().to_dict() == {
        "aime": 960,
        "math500": 4000,
        "math500-qwen3": 1000,
    }
    assert not cot.duplicated(["benchmark", "problem_id", "seed", "sample_idx"]).any()
    online = data[ONLINE]
    assert not online.duplicated(["run_id", "method", "problem_id", "seed", "sample_idx"]).any()
    assert not data[REPLAY].duplicated(["benchmark", "method", "config", "problem_id"]).any()


def test_transfer_rows_stay_out_of_the_hypotheses(result):
    """Qwen3-8B is a transfer test: replays and logs only, never part of H1-H3."""
    rows = [r for r in result["table"] if r["benchmark"] == TRANSFER]
    assert {r["source"] for r in rows} == {"replay", "logs"}
    assert set(result["h3"]["benchmarks"]) == {"math500", "aime"}
    assert result["h2"]["n_problems"] == 322
    assert "Qwen3-8B" in markdown(result)


def test_released_answers_are_short(data):
    """Only final answers are released, never reasoning text."""
    assert data[COT].extracted.str.len().max() < 300
    assert data[ONLINE].answer.str.len().max() < 300
    for col in ("answer", "cot_answer", "extracted"):
        assert data[RESTART][col].str.len().max() < 300


def test_restart_samples_are_complete(data):
    df = data[RESTART]
    assert len(df) == 968
    assert set(df.groupby("problem_id").size()) == {4}
    assert not df.duplicated(["problem_id", "seed", "sample_idx"]).any()


def test_h4_matches_the_reported_numbers(result):
    """The numbers in the report, from the frozen analysis of the full logs."""
    h4 = result["h4"]
    assert h4["H4_supported"]
    assert h4["n_problems"] == 242
    assert h4["table"]["restart"]["accuracy"] == pytest.approx(0.45144628099173556)
    assert h4["table"]["restart"]["tokens"] == pytest.approx(29488.7803030303)
    assert h4["H4a_vs_brake"]["d_accuracy_ci95"] == pytest.approx([0.0547521, 0.1157025], abs=1e-6)
    b = h4["H4b_vs_majority_equal_tokens"]
    assert b["d_accuracy"] == pytest.approx(0.06959015763553211)
    assert b["d_accuracy_ci95"] == pytest.approx([0.0379611, 0.1012187], abs=1e-6)


def test_partial_online_method_is_labelled(result):
    names = {r["name"]: r["n_problems"] for r in result["table"] if r["benchmark"] == "math500"}
    assert names["Brake only (ours), levels 4-5 only"] == 262
    assert "levels 4-5 only" in markdown(result)


def test_missing_answer_survives_the_round_trip(tmp_path):
    cot = pd.DataFrame(
        {
            "benchmark": "aime",
            "problem_id": ["a", "b", "c"],
            "level": pd.array([None] * 3, dtype="Int64"),
            "extracted": [None, "NA", "007"],
            "correct": [0, 1, 1],
            "truncated": [1, 0, 0],
        }
    )
    for name in (COT, REPLAY, ONLINE, RESTART):
        write_csv(cot, tmp_path / name)
    rows = cot_samples(load(tmp_path), "aime")
    assert [r["extracted"] for r in rows] == [None, "NA", "007"]
    assert [r["correct"] for r in rows] == [False, True, True]


def test_write_csv_is_deterministic(tmp_path):
    df = pd.DataFrame({"x": [1, 2]})
    write_csv(df, tmp_path / "a.csv.gz")
    write_csv(df, tmp_path / "b.csv.gz")
    a, b = ((tmp_path / f"{n}.csv.gz").read_bytes() for n in "ab")
    assert a == b or a.replace(b"a.csv", b"b.csv") == b


def test_diff_reports_changes():
    a = {"x": [1.0, 2.0], "s": "k"}
    assert diff(a, {"x": [1.0, 2.0 + 1e-12], "s": "k"}) == []
    assert diff(a, {"x": [1.0, 2.1], "s": "k"}) == ["/x[1]: 2.0 != 2.1"]
    assert diff(a, {"x": [1.0], "s": "j", "z": 1}) == [
        "/z: only on one side",
        "/x: length 2 != 1",
        "/s: 'k' != 'j'",
    ]
