"""Answer grading with math-verify (spec C.6, module 8).

Predictions are graded boxed-only: the last `\\boxed{...}` is extracted first, so a
response with no box gets status `no_answer` and is never credited (math-verify #105).
`verify(gold, pred)` is called with the gold answer first, because it is not symmetric.

math-verify enforces its timeouts with `signal.alarm`, which only works in the main
thread of a process. `Grader` therefore runs every comparison in a worker process.
On POSIX the workers use math-verify's own timeouts. The parent also enforces an outer
wall-clock timeout per item and rebuilds the pool if a worker hangs. On Windows the
inner timeouts are disabled (math-verify's Windows fallback cannot pickle its closure),
so only the outer timeout applies. Windows is for development only.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, Self

from bob.grading.extract import last_boxed

Status = Literal["ok", "no_answer", "parse_error", "timeout", "error"]

INNER_TIMEOUT_S = 5
# math-verify's own timeouts need signal.alarm, so they are only used on POSIX.
DEFAULT_INNER_TIMEOUT = INNER_TIMEOUT_S if os.name == "posix" else None
OUTER_TIMEOUT_S = 60


@dataclass(frozen=True)
class GradeResult:
    extracted: str | None
    correct: bool
    status: Status


def _clean_boxed_content(content: str) -> str:
    """Drop surrounding whitespace and one trailing period (math-verify #85)."""
    content = content.strip()
    if content.endswith(".") and not content.endswith("\\."):
        content = content[:-1].rstrip()
    return content


def grade_one(
    pred_text: str, gold: str, inner_timeout: int | None = DEFAULT_INNER_TIMEOUT
) -> GradeResult:
    """Grade one prediction in the current process.

    Call this directly only from the main thread of a process (tests, workers).
    """
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    from math_verify.errors import TimeoutException
    from math_verify.parser import NormalizationConfig

    boxed = last_boxed(pred_text)
    if boxed is None:
        return GradeResult(None, False, "no_answer")
    content = _clean_boxed_content(boxed)
    if not content:
        return GradeResult(content, False, "no_answer")

    pred_config = [
        LatexExtractionConfig(
            try_extract_without_anchor=False,
            boxed_match_priority=0,
            normalization_config=NormalizationConfig(
                basic_latex=True,
                units=True,
                malformed_operators=True,
                nits=True,
                boxed="all",
                equations=False,
            ),
        )
    ]
    gold_config = [LatexExtractionConfig(), ExprExtractionConfig()]
    try:
        pred_parsed = parse(
            "\\boxed{" + content + "}",
            extraction_config=pred_config,
            parsing_timeout=inner_timeout,
            raise_on_error=True,
        )
        gold_parsed = parse(
            "$" + gold + "$",
            extraction_config=gold_config,
            parsing_timeout=inner_timeout,
            raise_on_error=True,
        )
    except TimeoutException:
        return GradeResult(content, False, "timeout")
    except Exception:  # noqa: BLE001 - any parser failure is a graded status, not a crash
        return GradeResult(content, False, "parse_error")
    if not pred_parsed or not gold_parsed:
        return GradeResult(content, False, "parse_error")
    try:
        correct = verify(
            gold_parsed, pred_parsed, timeout_seconds=inner_timeout, raise_on_error=True
        )
    except TimeoutException:
        return GradeResult(content, False, "timeout")
    except Exception:  # noqa: BLE001 - same for the comparison step
        return GradeResult(content, False, "error")
    return GradeResult(content, bool(correct), "ok")


def _worker(args: tuple[str, str]) -> GradeResult:
    pred_text, gold = args
    return grade_one(pred_text, gold)


class Grader:
    """Grades (prediction, gold) pairs in a pool of worker processes."""

    def __init__(self, workers: int = 4, outer_timeout: float = OUTER_TIMEOUT_S):
        self.workers = workers
        self.outer_timeout = outer_timeout
        self._ctx = mp.get_context("spawn")
        self._pool = None

    def __enter__(self) -> Self:
        self._pool = self._ctx.Pool(self.workers)
        return self

    def __exit__(self, *exc) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def _restart(self) -> None:
        self.__exit__()
        self.__enter__()

    def grade(self, pred_text: str, gold: str) -> GradeResult:
        return self.grade_many([(pred_text, gold)])[0]

    def grade_many(self, pairs: Iterable[tuple[str, str]]) -> list[GradeResult]:
        if self._pool is None:
            raise RuntimeError("use Grader inside a `with` block")
        items: Sequence[tuple[str, str]] = list(pairs)
        results: list[GradeResult | None] = [None] * len(items)
        start = 0
        while start < len(items):
            pending = [
                self._pool.apply_async(_worker, (items[i],)) for i in range(start, len(items))
            ]
            for offset, job in enumerate(pending):
                i = start + offset
                try:
                    results[i] = job.get(timeout=self.outer_timeout)
                except mp.TimeoutError:
                    # A worker is stuck. Kill the pool and resubmit everything after this item.
                    results[i] = GradeResult(None, False, "timeout")
                    self._restart()
                    start = i + 1
                    break
                except Exception:  # noqa: BLE001 - a crashed worker grades as an error
                    results[i] = GradeResult(None, False, "error")
            else:
                start = len(items)
        return [r for r in results if r is not None]
