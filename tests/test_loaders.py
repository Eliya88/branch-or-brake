from collections import Counter

import pytest

from bob.data import loaders
from bob.data.loaders import Problem, problem_list_hash, sample_pilot, select


def _fake(n_per_level: int = 5) -> list[Problem]:
    return [
        Problem(f"p/{level}/{i}", "fake", f"question {level} {i}", "1", level=level)
        for level in range(1, 6)
        for i in range(n_per_level)
    ]


def test_select_is_deterministic_and_keeps_order():
    pool = _fake()
    a = select(pool, limit=7, seed=3)
    assert a == select(pool, limit=7, seed=3)
    assert len(a) == 7
    assert a == [p for p in pool if p in a]


def test_select_by_level():
    picked = select(_fake(), levels=[4, 5])
    assert {p.level for p in picked} == {4, 5}


def test_sample_pilot_respects_exclusion():
    pool = _fake(10)
    excluded = pool[:3]
    pilot = sample_pilot(pool, per_level=5, seed=0, exclude=excluded)
    assert Counter(p.level for p in pilot) == {lvl: 5 for lvl in range(1, 6)}
    assert not set(excluded) & set(pilot)


def test_problem_list_hash_ignores_order():
    pool = _fake()
    assert problem_list_hash(pool) == problem_list_hash(reversed(pool))


@pytest.mark.network
def test_benchmark_sizes():
    assert len(loaders.load_math500()) == 500
    assert len(loaders.load_aime2024()) == 30
    assert len(loaders.load_aime2025()) == 30


@pytest.mark.network
def test_math_train_has_no_math500_overlap():
    train = loaders.load_math_train()
    assert len(train) > 7400
    assert loaders.overlapping_ids(train, loaders.load_math500()) == []


@pytest.mark.network
def test_contests_size_ids_and_no_overlap():
    contests = loaders.load_contests()
    ids = [p.problem_id for p in contests]
    assert len(ids) == len(set(ids)) == 242
    assert not set(ids) & set(loaders.CONTEST_EXCLUDED)
    assert all(p.gold and "," not in p.gold for p in contests)
    for other in (loaders.load_math500(), loaders.load_aime(), loaders.load_math_train()):
        assert loaders.overlapping_ids(contests, other) == []
