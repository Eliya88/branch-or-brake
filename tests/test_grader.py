"""T7: grader behaviour (spec B.7, C.6)."""

import pytest

from bob.grading.extract import rewrap_probe_answer
from bob.grading.grader import Grader, grade_one

# (case, prediction, gold, expected correct, expected status)
CASES = [
    (
        "restated problem",
        "Find $x$ if $2x=6$. We need $2x = 6$, so $x = 3$.",
        "3",
        False,
        "no_answer",
    ),
    ("final-answer phrase, no box", "The final answer is $3$.", "3", False, "no_answer"),
    (
        "trailing period inside $...$",
        r"So the answer is $\frac{1}{3}.$",
        r"\frac{1}{3}",
        False,
        "no_answer",
    ),
    ("trailing period inside box", r"\boxed{\frac{1}{3}.}", r"\frac{1}{3}", True, "ok"),
    ("wrong with trailing period", r"\boxed{\frac{1}{4}.}", r"\frac{1}{3}", False, "ok"),
    ("units in prediction", r"\boxed{10\text{ cm}}", "10", True, "ok"),
    ("units in gold", r"\boxed{10}", r"10\text{ inches}", True, "ok"),
    ("wrong number with units", r"\boxed{12\text{ inches}}", r"10\text{ inches}", False, "ok"),
    ("interval", r"\boxed{(-\infty,2]}", r"(-\infty, 2]", True, "ok"),
    ("interval wrong bracket", r"\boxed{(-\infty,2)}", r"(-\infty, 2]", False, "ok"),
    ("degrees in prediction", r"\boxed{30^\circ}", "30", True, "ok"),
    ("degrees in gold", r"\boxed{30}", r"30^\circ", True, "ok"),
    ("wrong degrees", r"\boxed{60^\circ}", r"30^\circ", False, "ok"),
    ("last box is graded", r"\boxed{1} no wait \boxed{2}", "2", True, "ok"),
    ("earlier box is ignored", r"\boxed{2} no wait \boxed{1}", "2", False, "ok"),
    ("brace-less fraction", r"\boxed{\frac43}", r"\frac{4}{3}", True, "ok"),
    ("empty box", r"\boxed{}", "3", False, "no_answer"),
]


@pytest.mark.parametrize("name,pred,gold,correct,status", CASES, ids=[c[0] for c in CASES])
def test_grader_cases(name, pred, gold, correct, status):
    result = grade_one(pred, gold)
    assert result.correct is correct
    assert result.status == status


def test_rewrapped_probe_grades_like_boxed():
    rewrapped = rewrap_probe_answer("{42}\n</think>")
    assert grade_one(rewrapped, "42") == grade_one(r"\boxed{42}", "42")
    assert grade_one(rewrapped, "42").correct


def test_grader_pool_matches_direct_calls():
    pairs = [(pred, gold) for _, pred, gold, _, _ in CASES]
    with Grader(workers=2) as grader:
        pooled = grader.grade_many(pairs)
    assert [r.correct for r in pooled] == [c[3] for c in CASES]


@pytest.mark.network
def test_every_math500_gold_grades_correct():
    from bob.data.loaders import load_math500

    problems = load_math500()
    with Grader(workers=4) as grader:
        results = grader.grade_many(
            (r"The answer is \boxed{" + p.gold + "}.", p.gold) for p in problems
        )
    failures = [
        (p.problem_id, p.gold, r.status) for p, r in zip(problems, results) if not r.correct
    ]
    assert failures == []
