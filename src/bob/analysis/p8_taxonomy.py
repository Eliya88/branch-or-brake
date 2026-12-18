"""P8 failure taxonomy and D4 wrong-stop labelling packets (CPU, existing logs).

Stage `failures` (per P5 run): grades every branch of each frozen method's results and
gives each wrong problem one primary class, in this fixed order (set before reading any
case):

1. `vote_error`: some branch ended on a correct answer and the vote is wrong. Subclass
   `outvoted` (a correct branch reached the vote) or `pruned_correct` (only pruned branches
   were correct).
2. `budget_exhaustion`: no ballot, or every branch that reached the vote stopped at the
   token budget (`budget` or `budget_forced`, forced answer).
3. `false_confidence`: unbranched, the root stopped on a wrong answer (brake or EOS)
   without the uncertainty gate firing.
4. `all_branches_wrong`: branched and every branch wrong. Subclass is the D6a class.

`oscillation` is a flag on every failure, not a class: the root's valid probe answer
changes at least `OSC_SWITCHES` times in the second half of its probed checkpoints.
Writes `analysis/p8_failures.json` (counts) and `analysis/p8_failure_packets.jsonl`
(one packet per bob failure for hand labelling: question, gold, branches, text excerpts).

Stage `d4` (per P2 run): rebuilds the D4 wrong-stop records with the text cut at the exact
stop token (tokenizer of the generating model), plus the question and gold answer.
Writes `analysis/review_d4_packets.jsonl`.

Stage `summary`: joins hand labels (`--labels`, JSONL keyed by run, problem_id and, for
D4, seed, sample_idx) with the packets and writes the tables.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bob.analysis.branch_sweep_report import grade_rows
from bob.analysis.p5_report import load_method
from bob.analysis.review_diag import _valid_probe, classify_problem, exact_ci
from bob.orchestration import runinfo
from bob.orchestration.branch_sweep import FROZEN_METHODS
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root
from bob.orchestration.registry import load_registry_entry

OSC_SWITCHES = 3
EXCERPT = 2500
COT_RUN = {"math500": "p2-math500-gen", "aime": "p2-aime-gen"}
MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"


# ---------------------------------------------------------------- failures


def root_answers(r: dict[str, Any]) -> list[str]:
    root = next(b for b in r["branches"] if b["parent_id"] is None)
    return [a for a in (_valid_probe(c.get("probe")) for c in root["checkpoints"]) if a]


def switches(seq: Sequence[str]) -> int:
    return sum(1 for a, b in itertools.pairwise(seq) if a != b)


def oscillates(r: dict[str, Any]) -> bool | None:
    """None when the root logged no valid probe (EAGer probes nothing)."""
    seq = root_answers(r)
    return switches(seq[len(seq) // 2 :]) >= OSC_SWITCHES if seq else None


def failure_class(r: dict[str, Any], solvable: bool) -> dict[str, Any]:
    """Primary class of one graded wrong result (order in the module docstring)."""
    live = [b for b in r["branches"] if b["stop_reason"] != "pruned"]
    pruned = [b for b in r["branches"] if b["stop_reason"] == "pruned"]
    out: dict[str, Any] = {
        "n_branches": r["n_branches"],
        "solvable": solvable,
        "oscillation": oscillates(r),
        "root_switches": switches(root_answers(r)),
        "stop_reason": r["stop_reason"],
    }
    if any(b["correct"] for b in live):
        return {**out, "class": "vote_error", "subclass": "outvoted"}
    if any(b["correct"] for b in pruned):
        return {**out, "class": "vote_error", "subclass": "pruned_correct"}
    if not r.get("answer") or all(b["stop_reason"].startswith("budget") for b in live):
        return {**out, "class": "budget_exhaustion", "subclass": None}
    if r["n_branches"] <= 1:
        return {**out, "class": "false_confidence", "subclass": live[0]["stop_reason"]}
    d6 = classify_problem(r, solvable)
    return {**out, "class": "all_branches_wrong", "subclass": d6["class"]}


def _first_mention(text: str, ans: str | None) -> int | None:
    if not ans:
        return None
    m = re.search(r"(?<![\d.])" + re.escape(ans) + r"(?![\d.])", text)
    return m.start() if m else None


def packet(r: dict[str, Any], fc: dict[str, Any], question: str, gold: str) -> dict[str, Any]:
    branches = [
        {
            k: b.get(k)
            for k in (
                "branch_id",
                "parent_id",
                "fork_len",
                "stop_reason",
                "normalized",
                "correct",
                "group_conf",
                "stop_position",
            )
        }
        for b in r["branches"]
    ]
    voted = (
        max(r["vote"]["weights"].items(), key=lambda kv: kv[1])[0] if r["vote"]["weights"] else None
    )
    win = [
        b for b in r["branches"] if b.get("normalized") == voted and b["stop_reason"] != "pruned"
    ]
    w = max(win, key=lambda b: b.get("group_conf") or 0) if win else r["branches"][0]
    text = w.get("text") or ""
    first = _first_mention(text, voted)
    return {
        "problem_id": r["problem_id"],
        "question": question,
        "gold": gold,
        "voted": voted,
        **fc,
        "root_answer_runs": [(a, len(list(g))) for a, g in itertools.groupby(root_answers(r))],
        "branches": branches,
        "shown_branch": w["branch_id"],
        "first_mention_excerpt": text[max(0, first - 1500) : first + 300]
        if first is not None
        else None,
        "end_excerpt": text[-EXCERPT:],
        "label": "",
        "error_origin": "",
        "note": "",
    }


def stage_failures(run_id: str, tag: str, workers: int) -> tuple[dict, list[dict]]:
    cfg = load_registry_entry(run_id)
    root = run_root(cfg, tag)
    problems = {p.problem_id: p for p in load_problems(cfg)}
    gold = {k: p.gold for k, p in problems.items()}
    cot = run_root(load_registry_entry(COT_RUN[cfg.dataset.name]), tag)
    samples = [
        s for d in sorted(cot.glob("shard-*")) for s in runinfo.read_jsonl(d / "samples.jsonl")
    ]
    solvable = {s["problem_id"] for s in samples if s.get("correct") is True}
    report: dict[str, Any] = {"run": run_id, "osc_switches": OSC_SWITCHES, "methods": {}}
    packets: list[dict] = []
    for method in FROZEN_METHODS:
        if not (root / method).exists():
            continue
        rows, _ = load_method(root / method)
        grade_rows(rows, gold, workers)
        fails = []
        for r in rows:
            if r["correct"]:
                continue
            fc = failure_class(r, r["problem_id"] in solvable) | {"problem_id": r["problem_id"]}
            fails.append(fc)
            if method == "bob":
                p = problems[r["problem_id"]]
                packets.append(
                    {"run": run_id, "level": p.level, **packet(r, fc, p.question, p.gold)}
                )
        n = len(rows)
        cls = Counter(f["class"] for f in fails)
        sub = Counter(f"{f['class']}/{f['subclass']}" for f in fails)
        report["methods"][method] = {
            "n_problems": n,
            "n_wrong": len(fails),
            "classes": {
                k: {"n": v, "share_of_wrong": v / len(fails), "ci": exact_ci(v, len(fails))}
                for k, v in cls.items()
            },
            "subclasses": dict(sub),
            "oscillation_flag": sum(bool(f["oscillation"]) for f in fails),
            "oscillation_defined": sum(f["oscillation"] is not None for f in fails),
            "unsolvable": sum(not f["solvable"] for f in fails),
            "problems": fails,
        }
    return report, packets


# ---------------------------------------------------------------- D4 packets


def stage_d4(run_id: str, tag: str) -> list[dict]:
    from transformers import AutoTokenizer

    cfg = load_registry_entry(run_id)
    root = run_root(cfg, tag)
    problems = {p.problem_id: p for p in load_problems(cfg)}
    texts = {
        (s["problem_id"], s["seed"], s["sample_idx"]): s["text"]
        for d in sorted(root.glob("shard-*"))
        for s in runinfo.read_jsonl(d / "samples.jsonl")
    }
    tok = AutoTokenizer.from_pretrained(MODEL)
    out = []
    for rec in runinfo.read_jsonl(root / "analysis" / "review_d4_wrong_stops.jsonl"):
        text = texts[(rec["problem_id"], rec["seed"], rec["sample_idx"])]
        ids = tok(text, add_special_tokens=False)["input_ids"]
        head = tok.decode(ids[: rec["stop_position"]])
        n = len(head)
        p = problems[rec["problem_id"]]
        rec = {k: v for k, v in rec.items() if k != "context_approx"}
        out.append(
            {
                "run": run_id,
                "level": p.level,
                "question": p.question,
                "gold": p.gold,
                **rec,
                "later_answer_runs": [
                    (a, len(list(g))) for a, g in itertools.groupby(rec.pop("later_probe_answers"))
                ],
                "context_before_stop": text[max(0, n - EXCERPT) : n],
                "context_after_stop": text[n : n + 600],
                "label": "",
                "note": "",
            }
        )
    return out


# ---------------------------------------------------------------- summary


def summarize(
    packets: list[dict], labels: list[dict], keys: Sequence[str], by: Sequence[str]
) -> dict:
    lab = {tuple(x[k] for k in keys): x for x in labels}
    rows = []
    for p in packets:
        x = lab.get(tuple(p[k] for k in keys))
        if x is None:
            continue
        rows.append({**{k: p.get(k) for k in by}, **{k: v for k, v in x.items() if k not in keys}})
    out: dict[str, Any] = {"n_labelled": len(rows), "n_packets": len(packets)}
    for field in ("label", "error_origin"):
        if not rows or field not in rows[0]:
            continue
        for g in by:
            groups: dict[str, Counter] = {}
            for r in rows:
                groups.setdefault(str(r.get(g)), Counter())[r[field]] += 1
            out[f"{field}_by_{g}"] = {
                k: {
                    lbl: {"n": n, "share": n / sum(c.values()), "ci": exact_ci(n, sum(c.values()))}
                    for lbl, n in c.most_common()
                }
                for k, c in groups.items()
            }
        tot = Counter(r[field] for r in rows)
        out[field] = {
            k: {"n": n, "share": n / len(rows), "ci": exact_ci(n, len(rows))}
            for k, n in tot.most_common()
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["failures", "d4", "summary"])
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--labels", type=Path, help="summary: hand-label JSONL")
    ap.add_argument("--kind", choices=["failures", "d4"], default="failures")
    ap.add_argument("--out", type=Path, help="summary: output JSON")
    args = ap.parse_args(argv)

    def dump(path: Path, obj: Any) -> None:
        path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

    def dump_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    if args.stage == "summary":
        name = "p8_failure_packets.jsonl" if args.kind == "failures" else "review_d4_packets.jsonl"
        packets = [
            p
            for run in args.run
            for p in runinfo.read_jsonl(
                run_root(load_registry_entry(run), args.tag) / "analysis" / name
            )
        ]
        labels = list(runinfo.read_jsonl(args.labels))
        if args.kind == "failures":
            res = summarize(packets, labels, ("run", "problem_id"), ("run",))
        else:
            res = summarize(
                packets,
                labels,
                ("run", "problem_id", "seed", "sample_idx"),
                ("run", "false_brake", "auto_label"),
            )
        dump(args.out, res)
        print(
            json.dumps(
                {k: v for k, v in res.items() if not k.startswith(("label_by", "error_origin_by"))},
                indent=2,
                default=str,
            )
        )
        return
    for run in args.run:
        out = run_root(load_registry_entry(run), args.tag) / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        if args.stage == "failures":
            rep, packets = stage_failures(run, args.tag, args.workers)
            dump(out / "p8_failures.json", rep)
            dump_jsonl(out / "p8_failure_packets.jsonl", packets)
            print(
                run,
                {
                    m: (v["n_wrong"], {k: c["n"] for k, c in v["classes"].items()})
                    for m, v in rep["methods"].items()
                },
            )
        else:
            rows = stage_d4(run, args.tag)
            dump_jsonl(out / "review_d4_packets.jsonl", rows)
            print(run, len(rows), "D4 packets")


if __name__ == "__main__":
    main()
