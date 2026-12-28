"""The exploratory H4 numbers in Section 5.5 of the report come from the released samples."""

import pytest

from bob.analysis.reproduce import RESTART, load
from bob.analysis.restart_breakdown import breakdown


@pytest.fixture(scope="module")
def out():
    return breakdown(load()[RESTART], n_boot=50)  # the point estimates do not depend on n_boot


def test_parts(out):
    got = {
        k: (round(100 * r["accuracy_b"], 1), round(100 * r["d_tokens_rel"], 1))
        for k, r in out["parts"].items()
    }
    assert got["one sample with the limit"][0] == 34.8
    assert got["no limit"] == (47.3, -31.4)
    assert got["always 4 samples"] == (45.1, -10.6)
    assert got["same rule on CoT"] == (45.2, -13.9)
    assert got["same rule on CoT, no probe fallback"][0] == 44.2
    assert got["Majority@4, shortest tie-break"][0] == 47.5


def test_equal_tokens(out):
    got = {k: round(100 * r["d_accuracy"], 1) for k, r in out["equal"].items()}
    assert got == {"as frozen": 7.0, "cut-off traces do not vote": 6.9, "shortest tie-break": 3.6}


def test_agreement(out):
    assert [round(100 * x, 1) for x in out["agreement"]] == [47.1, 79.8, 14.3]
