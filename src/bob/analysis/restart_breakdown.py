"""Exploratory breakdown of Brake + Restart (report, Section 5.5), made after the H4 result was known.

    python -m bob.analysis.restart_breakdown

Reads `released/restart.csv.gz`. The frozen H4 analysis (`bob.analysis.restart`) is not changed.
"""

import argparse
import itertools

import numpy as np
import pandas as pd

from bob.analysis.p4_replay import majority_at_n
from bob.analysis.p5_report import paired_bootstrap
from bob.analysis.reproduce import RESTART, load
from bob.analysis.restart import RestartParams, Sample, equal_token_bootstrap, restart_table

NO_CAP = 10**9
NEVER_AGREE = 5  # more than the 4 samples, so the rule always draws all of them


def by_problem(df: pd.DataFrame) -> dict:
    return {q: g.to_dict("records") for q, g in df.groupby("problem_id")}


def samples(groups: dict, answer: str, correct: str, tokens: str, fallback: bool = True) -> dict:
    return {
        q: [
            Sample(
                r[answer] or None,
                bool(r[correct]),
                int(r[tokens]),
                bool(r["fallback"]) if fallback else None,
            )
            for r in g
        ]
        for q, g in groups.items()
    }


def logged(df: pd.DataFrame, cut_off_votes: bool) -> list[dict]:
    """The CoT samples for Majority@N, with or without the votes of cut-off traces."""
    return [
        {
            **r,
            "extracted": (r["extracted"] or None) if cut_off_votes or not r["truncated"] else None,
            "correct": bool(r["extracted_correct"]),
        }
        for r in df.to_dict("records")
    ]


def shortest_tie_majority(groups: dict, n: int) -> pd.DataFrame:
    """Majority@N over full CoT samples. A tie goes to the shortest tied sample, as in our rule."""
    out = {}
    for q, g in groups.items():
        acc = []
        for combo in itertools.combinations(g, n):
            v = [r for r in combo if r["extracted"]]
            size = {r["extracted"]: sum(s["extracted"] == r["extracted"] for s in v) for r in v}
            top = [r for r in v if size[r["extracted"]] == max(size.values())]
            acc.append(min(top, key=lambda r: r["gen_tokens"])["extracted_correct"] if top else 0)
        out[q] = {
            "correct": np.mean(acc),
            "total_generated": n * np.mean([r["gen_tokens"] for r in g]),
        }
    return pd.DataFrame.from_dict(out, orient="index")


def agreement(groups: dict, cap: int = 12_000) -> tuple[float, float, float]:
    """How often two samples agree, and the accuracy with and without agreement."""
    yes, no = [], []
    for g in groups.values():
        for order in itertools.permutations(g):
            votes = []
            for r in order:
                if r["tokens"] <= cap and r["answer"]:
                    if any(v["answer"] == r["answer"] for v in votes):
                        yes.append(r["correct"])
                        break
                    votes.append(r)
            else:
                no.append(
                    min(votes, key=lambda r: r["tokens"])["correct"]
                    if votes
                    else order[0]["fallback"] == 1
                )
    return len(yes) / (len(yes) + len(no)), float(np.mean(yes)), float(np.mean(no))


def breakdown(df: pd.DataFrame, n_boot: int = 10_000) -> dict:
    """The rule against each variant (`parts`), and against Majority@N at equal tokens (`equal`)."""
    groups = by_problem(df)
    braked = samples(groups, "answer", "correct", "tokens")
    cot = ("cot_answer", "cot_correct", "gen_tokens")
    short = {n: shortest_tie_majority(groups, n) for n in range(1, 5)}
    rule = restart_table(braked)
    parts = {
        "one sample with the limit": restart_table(braked, RestartParams(1, 1)),
        "no limit": restart_table(braked, RestartParams(cap=NO_CAP)),
        "always 4 samples": restart_table(braked, RestartParams(agree=NEVER_AGREE)),
        "same rule on CoT": restart_table(samples(groups, *cot)),
        "same rule on CoT, no probe fallback": restart_table(samples(groups, *cot, fallback=False)),
        "Majority@4, shortest tie-break": short[4],
    }
    equal = {
        "as frozen": majority_at_n(logged(df, True), range(1, 5)),
        "cut-off traces do not vote": majority_at_n(logged(df, False), range(1, 5)),
        "shortest tie-break": short,
    }
    return {
        "parts": {k: paired_bootstrap(rule, v, n_boot) for k, v in parts.items()},
        "equal": {k: equal_token_bootstrap(rule, v, n_boot) for k, v in equal.items()},
        "agreement": agreement(groups),
    }


def _gain(r: dict) -> str:
    lo, hi = r["d_accuracy_ci95"]
    return f"{100 * r['d_accuracy']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] pp"


def main() -> None:
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    df = load()[RESTART]
    out = breakdown(df)
    print("Brake + Restart against:")
    for name, r in out["parts"].items():
        acc = f"{100 * r['accuracy_a']:.1f} vs {100 * r['accuracy_b']:.1f}"
        print(f"  {name}: {acc}, {_gain(r)}, tokens {100 * r['d_tokens_rel']:+.1f}%")
    print("Against Majority@N at equal tokens (H4b):")
    for name, r in out["equal"].items():
        print(f"  {name}: {_gain(r)}")
    share, yes, no = out["agreement"]
    print(
        f"Two samples agree in {100 * share:.1f}%, correct {100 * yes:.1f}%, otherwise {100 * no:.1f}%"
    )
    cut = df[df.truncated == 1]
    print(
        f"Cut-off traces {len(cut)}, with an answer {(cut.extracted != '').sum()}, correct {cut.extracted_correct.sum()}"
    )


if __name__ == "__main__":
    main()
