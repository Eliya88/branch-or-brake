"""Dataset loaders with pinned Hugging Face revisions (spec C.5).

Every loader returns a list of `Problem` in a fixed order. Revisions are commit SHAs,
so a run is reproducible even if a dataset repo changes. GPQA is not loaded here yet
(row 14 is cut first). When it is added, read the token from `HF_TOKEN` and never
write its examples to the repo, slides or report.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass

from bob.grading.extract import last_boxed


@dataclass(frozen=True)
class DatasetPin:
    repo: str
    revision: str


PINS: dict[str, DatasetPin] = {
    "math500": DatasetPin("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "math_train": DatasetPin(
        "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"
    ),
    "aime2024": DatasetPin("Maxwell-Jia/AIME_2024", "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792"),
    "aime2025": DatasetPin("opencompass/AIME2025", "a6ad95f611d72cf628a80b58bd0432ef6638f958"),
    # MathArena copies of 2025-2026 contests, all held after the main model's release (FREEZE-2)
    "aime_2026": DatasetPin("MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112"),
    "hmmt_feb_2026": DatasetPin(
        "MathArena/hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664"
    ),
    "hmmt_nov_2025": DatasetPin(
        "MathArena/hmmt_nov_2025", "118dbfb45c4c9467c672268ed55166642897aa46"
    ),
    "hmmt_feb_2025": DatasetPin(
        "MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1"
    ),
    "brumo_2025": DatasetPin("MathArena/brumo_2025", "6de9bc0987f5710c6376ee980e1483dbeb55cfda"),
    "cmimc_2025": DatasetPin("MathArena/cmimc_2025", "7b3ca7c4b417d31b1f97f781f39fc4f97f1b9185"),
    "smt_2025": DatasetPin("MathArena/smt_2025", "d8e99d83f1583842f46d4953cd960eea5d887e45"),
}

CONTESTS = (
    "aime_2026",
    "hmmt_feb_2026",
    "hmmt_nov_2025",
    "hmmt_feb_2025",
    "brumo_2025",
    "cmimc_2025",
    "smt_2025",
)
# Fixed before the run, from the gold answers only: the task must have one exact answer.
CONTEST_EXCLUDED = {
    "hmmt_feb_2025/10": "two values",
    "brumo_2025/23": "four values",
    "smt_2025/32": "a triple",
    "cmimc_2025/30": "a rounded decimal",
}

MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


@dataclass(frozen=True)
class Problem:
    problem_id: str
    benchmark: str
    question: str
    gold: str
    level: int | None = None
    subject: str | None = None


def _load(name: str, config: str | None = None, split: str = "test"):
    from datasets import load_dataset

    pin = PINS[name]
    return load_dataset(pin.repo, config, split=split, revision=pin.revision)


def load_math500() -> list[Problem]:
    rows = _load("math500", split="test")
    return [
        Problem(
            problem_id=r["unique_id"],
            benchmark="math500",
            question=r["problem"],
            gold=r["answer"],
            level=int(r["level"]),
            subject=r["subject"],
        )
        for r in rows
    ]


def _parse_math_level(text: str) -> int | None:
    m = re.fullmatch(r"Level (\d)", text.strip())
    return int(m.group(1)) if m else None


def load_math_train() -> list[Problem]:
    """MATH train split, all seven subjects. Gold is the last box in the reference solution.

    Ids are `train/<subject>/<row index>` at the pinned revision. Rows without a
    parseable level or a boxed answer are dropped.
    """
    problems = []
    for subject in MATH_SUBJECTS:
        rows = _load("math_train", config=subject, split="train")
        for idx, r in enumerate(rows):
            gold = last_boxed(r["solution"])
            level = _parse_math_level(r["level"])
            if gold is None or level is None:
                continue
            problems.append(
                Problem(
                    problem_id=f"train/{subject}/{idx}",
                    benchmark="math_train",
                    question=r["problem"],
                    gold=gold,
                    level=level,
                    subject=r["type"],
                )
            )
    return problems


def load_aime2024() -> list[Problem]:
    rows = _load("aime2024", split="train")
    problems = [
        Problem(
            problem_id=r["ID"], benchmark="aime2024", question=r["Problem"], gold=str(r["Answer"])
        )
        for r in rows
    ]
    return sorted(problems, key=lambda p: _aime_sort_key(p.problem_id))


def load_aime2025() -> list[Problem]:
    """Both AIME 2025 contests. The source has no id column, so row i is problem i + 1."""
    problems = []
    for part in ("I", "II"):
        rows = _load("aime2025", config=f"AIME2025-{part}", split="test")
        for idx, r in enumerate(rows):
            problems.append(
                Problem(
                    problem_id=f"2025-{part}-{idx + 1}",
                    benchmark="aime2025",
                    question=r["question"],
                    gold=str(r["answer"]),
                )
            )
    return problems


def load_contests() -> list[Problem]:
    """The FREEZE-2 test set: seven MathArena contests, 246 problems minus CONTEST_EXCLUDED.

    Ids are `<contest>/<problem number>`.
    """
    problems = []
    for name in CONTESTS:
        rows = sorted(_load(name, split="train"), key=lambda r: int(r["problem_idx"]))
        for r in rows:
            pid = f"{name}/{r['problem_idx']}"
            if pid not in CONTEST_EXCLUDED:
                problems.append(
                    Problem(
                        problem_id=pid,
                        benchmark="contests",
                        question=r["problem"],
                        gold=str(r["answer"]),
                    )
                )
    return problems


def _aime_sort_key(problem_id: str) -> tuple[int, int, int]:
    year, part, number = problem_id.split("-")
    return int(year), len(part), int(number)


def load_pilot() -> list[Problem]:
    """The P2 pilot: 60 MATH-train problems per level, none with a MATH-500 question text."""
    return sample_pilot(load_math_train(), per_level=60, seed=0, exclude=load_math500())


def load_aime() -> list[Problem]:
    """AIME 2024 and 2025 together (60 problems)."""
    return load_aime2024() + load_aime2025()


LOADERS = {
    "math500": load_math500,
    "math_train": load_math_train,
    "aime2024": load_aime2024,
    "aime2025": load_aime2025,
    "aime": load_aime,
    "contests": load_contests,
    "pilot": load_pilot,
}


def load(name: str) -> list[Problem]:
    if name not in LOADERS:
        raise KeyError(f"unknown dataset {name!r}, expected one of {sorted(LOADERS)}")
    return LOADERS[name]()


def select(
    problems: Iterable[Problem],
    limit: int | None = None,
    levels: Iterable[int] | None = None,
    seed: int = 0,
) -> list[Problem]:
    """Filter by level, then draw `limit` problems at random with `seed` (all if None).

    The result keeps the loader's order, so shards stay stable.
    """
    pool = list(problems)
    if levels is not None:
        wanted = set(levels)
        pool = [p for p in pool if p.level in wanted]
    if limit is None or limit >= len(pool):
        return pool
    keep = set(random.Random(seed).sample(range(len(pool)), limit))
    return [p for i, p in enumerate(pool) if i in keep]


def problem_list_hash(problems: Iterable[Problem]) -> str:
    """SHA-256 over the sorted problem ids, for the RunManifest."""
    ids = "\n".join(sorted(p.problem_id for p in problems))
    return hashlib.sha256(ids.encode("utf-8")).hexdigest()


def text_key(text: str) -> str:
    """Hash of the question with whitespace collapsed, for overlap checks."""
    norm = " ".join(text.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def overlapping_ids(a: Iterable[Problem], b: Iterable[Problem]) -> list[tuple[str, str]]:
    """Pairs (id in a, id in b) whose question text matches after whitespace normalization."""
    index = {text_key(p.question): p.problem_id for p in b}
    return [(p.problem_id, index[text_key(p.question)]) for p in a if text_key(p.question) in index]


def sample_pilot(
    pool: Iterable[Problem], per_level: int = 60, seed: int = 0, exclude: Iterable[Problem] = ()
) -> list[Problem]:
    """Draw `per_level` problems from each MATH level 1-5, skipping any text in `exclude`.

    Deterministic for a given pool, seed and exclusion set.
    """
    excluded = {text_key(p.question) for p in exclude}
    rng = random.Random(seed)
    chosen = []
    for level in range(1, 6):
        candidates = sorted(
            (p for p in pool if p.level == level and text_key(p.question) not in excluded),
            key=lambda p: p.problem_id,
        )
        if len(candidates) < per_level:
            raise ValueError(f"level {level} has only {len(candidates)} candidates")
        chosen.extend(rng.sample(candidates, per_level))
    return chosen
