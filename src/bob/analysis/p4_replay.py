"""P4 brake replays on the test logs (spec D row 5): CoT, Majority@N, DEER, Dynasor, EAT and
brake-only ours, from the P-Gen logs, no GPU.

    python -m bob.analysis.p4_replay --run p2-math500-gen [--workers 8]

Nothing is chosen here. Every configuration of the final pilot calibration
(`p2-pilot-gen/main/analysis/calibration.json`, the FREEZE-1 artifact) is replayed with its
pilot parameters, so the test logs give each method's full operating curve for the Pareto
comparison (H3), and the FREEZE-1 configuration of each method is marked `frozen`: ours is
`det+tc_K2_l0.998_g128` (the override in the note), DEER, Dynasor and EAT are the pilot
rule's picks. The drift diagnostic keeps its pilot threshold, and drift is centered with the
pilot mean hidden state, as in FREEZE-1. On another model's log (row 13, Qwen3-8B) the pilot
center does not apply, so drift configurations are skipped. All other thresholds stay the
pilot's, which makes that replay a transfer test.

Replays use the annotated traces (4 per MATH-500 problem, 8 per AIME problem) and score them
as in calibration (`calibrate.summarize`, CoT replayed on the same traces as the reference).
Each configuration also gets a paired bootstrap against that CoT over problems (per-problem
means over the annotated samples, 10,000 resamples), pooled, per AIME year and per MATH level.

Majority@N uses every logged sample (8 or 16 per problem): for each N, the expected accuracy
over all N-subsets of a problem's samples (a random 5,000 when there are more), voting on
the normalized extracted answer, ties broken uniformly at random (the expectation over the
tied answers), so the result does not depend on the sample order. Mean tokens
are N times the problem's mean generated tokens. Majority@1 is CoT over all samples.

Output, under `<run>/main/analysis/`: `p4_replay.json` and `p4_replay_traces.parquet`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from bob.analysis.branch_sweep_report import BRAKE_CONFIG
from bob.analysis.calibrate import (
    Config,
    load_traces,
    run_config,
    run_configs,
    summarize,
)
from bob.analysis.p5_report import N_RESAMPLES, paired_bootstrap, subsets
from bob.controller.baselines import EatParams
from bob.controller.policy import BrakeParams
from bob.grading.extract import normalize_answer
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, load_problems, run_root
from bob.orchestration.registry import load_registry_entry

PILOT_RUN = "p2-pilot-gen"
MAX_SUBSETS = 5_000
# Test logs are annotated with the DEER wording only (annotate_run's default off the pilot),
# so the pilot-only dynasor-wording sensitivity configs cannot be replayed on them.
TEST_TEMPLATES = ("deer",)


def frozen_configs(
    calibration: dict[str, Any], templates: Sequence[str] = TEST_TEMPLATES, drift: bool = True
) -> tuple[list[Config], dict[str, str], list[str]]:
    """Every pilot configuration with its pilot parameters, the frozen name per method, and the
    configurations skipped because their probe wording is not annotated on the test logs, or
    because they read drift and `drift` is False."""
    configs, skipped = [], []
    for r in calibration["configs"]:
        cls = EatParams if r["method"] == "eat" else BrakeParams
        params = cls(**r["params"])
        if getattr(params, "template_id", None) not in (None, *templates) or (
            not drift and getattr(params, "use_drift", False)
        ):
            skipped.append(f"{r['method']}/{r['name']}")
            continue
        configs.append(
            Config(
                r["method"],
                r["name"],
                params,
                select=r["select"],
                candidate=r["candidate"],
                note=r["note"],
            )
        )
    frozen = {m: c["config"] for m, c in calibration["chosen"].items()}
    frozen[BRAKE_CONFIG[0]] = BRAKE_CONFIG[1]
    names = {(c.method, c.name) for c in configs}
    missing = [(m, n) for m, n in frozen.items() if (m, n) not in names]
    if missing:
        raise ValueError(f"frozen configurations not in the calibration: {missing}")
    return configs, frozen, skipped


def per_problem(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return (
        df.assign(correct=df.correct.astype(float))
        .groupby("problem_id")
        .agg(correct=("correct", "mean"), total_generated=("total_generated", "mean"))
    )


def majority_correct(answers: Sequence[str | None], correct: Sequence[bool]) -> float:
    """Expected correctness of a majority vote over normalized answers.

    Ties are broken uniformly at random, so the result is the mean over the tied top answers
    (each answer's correctness is the mean over the samples that gave it). Symmetric ties
    make Majority@N invariant to the order of the samples. Missing or empty answers do not
    vote, and no answer at all is wrong.
    """
    members: dict[str, list[bool]] = {}
    for a, ok in zip(answers, correct, strict=True):
        if a:
            members.setdefault(a, []).append(bool(ok))
    if not members:
        return 0.0
    top = max(len(v) for v in members.values())
    tied = [v for v in members.values() if len(v) == top]
    return float(np.mean([np.mean(v) for v in tied]))


def majority_at_n(
    samples: Sequence[dict[str, Any]], ns: Sequence[int], seed: int = 0
) -> dict[int, pd.DataFrame]:
    """Per N, per-problem expected Majority@N accuracy and mean tokens."""
    rng = np.random.default_rng(seed)
    by_problem: dict[str, list[dict[str, Any]]] = {}
    for s in sorted(samples, key=lambda s: (s["problem_id"], s["seed"], s["sample_idx"])):
        by_problem.setdefault(s["problem_id"], []).append(s)
    out: dict[int, pd.DataFrame] = {}
    for n in ns:
        recs = []
        for pid, ss in by_problem.items():
            if n > len(ss):
                continue
            ans = [normalize_answer(s.get("extracted")) for s in ss]
            ok = [s.get("correct") is True for s in ss]
            k = len(ss)
            if math.comb(k, n) <= MAX_SUBSETS:
                combos: Sequence[Sequence[int]] = list(itertools.combinations(range(k), n))
            else:
                combos = [sorted(rng.choice(k, n, replace=False)) for _ in range(MAX_SUBSETS)]
            acc = np.mean(
                [majority_correct([ans[i] for i in c], [ok[i] for i in c]) for c in combos]
            )
            tok = n * float(np.mean([s["gen_tokens"] for s in ss]))
            recs.append({"problem_id": pid, "correct": float(acc), "total_generated": tok})
        out[n] = pd.DataFrame(recs).set_index("problem_id")
    return out


def _boot(t: pd.DataFrame, cot: pd.DataFrame, groups: dict[str, set[str]], n: int) -> dict:
    return {
        g: paired_bootstrap(t[t.index.isin(ids)], cot[cot.index.isin(ids)], n)
        for g, ids in groups.items()
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="P-Gen test run (p2-math500-gen, p2-aime-gen)")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--annot", default="annot")
    ap.add_argument("--layer", type=int, default=18, help="centered drift layer (FREEZE-1)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=N_RESAMPLES)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.run)
    if cfg.run_id == PILOT_RUN:
        raise SystemExit("p4_replay is for the test logs, the pilot is calibrate's")
    root = run_root(cfg, args.tag)
    pilot = run_root(load_registry_entry(PILOT_RUN), args.tag) / "analysis"
    cal_path = pilot / "calibration.json"
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    pilot_model = load_registry_entry(PILOT_RUN).model.id
    same_model = cfg.model.id == pilot_model
    configs, frozen, skipped = frozen_configs(calibration, drift=same_model)
    max_new = cfg.sampling.max_new_tokens
    cap = 2 * max_new

    traces = load_traces(
        root, pilot / "center.npz" if same_model else None, args.layer, args.annot, args.workers
    )
    cot_rows = run_config(traces, None, max_new)
    per_cfg = run_configs(traces, configs, max_new, args.workers)
    cot_pp = per_problem(cot_rows)
    levels = {p.problem_id: p.level for p in load_problems(cfg)}
    groups = subsets(cfg.dataset.name, sorted(cot_pp.index), levels)

    results, frames = [], [pd.DataFrame(cot_rows).assign(method="cot", config="cot")]
    for c, rows in zip(configs, per_cfg, strict=True):
        results.append(
            {
                "method": c.method,
                "name": c.name,
                "frozen": frozen.get(c.method) == c.name,
                "candidate": c.candidate,
                "select": c.select,
                "note": c.note,
                **summarize(rows, cot_rows, cap),
                "vs_cot": _boot(per_problem(rows), cot_pp, groups, args.resamples),
            }
        )
        frames.append(pd.DataFrame(rows).assign(method=c.method, config=c.name))

    samples = [
        r for d in sorted(root.glob("shard-*")) for r in runinfo.read_jsonl(d / "samples.jsonl")
    ]
    k = cfg.sampling.n_samples * len(cfg.sampling.seeds)
    ns = sorted({1, *[2**i for i in range(1, int(math.log2(k)) + 1)], k})
    maj = majority_at_n(samples, ns)
    majority = {
        n: {
            "accuracy": float(t.correct.mean()),
            "mean_total_generated": float(t.total_generated.mean()),
            "n_problems": len(t),
            "vs_cot_all_samples": _boot(t, maj[1], groups, args.resamples),
        }
        for n, t in maj.items()
    }

    report = {
        "run_id": cfg.run_id,
        "model": cfg.model.id,
        "annot": args.annot,
        "dataset": cfg.dataset.name,
        "n_traces": len(traces),
        "n_problems": int(cot_pp.shape[0]),
        "max_new_tokens": max_new,
        "problem_cap": cap,
        "layer": args.layer,
        "calibration": {
            "path": str(cal_path),
            "sha256": hashlib.sha256(cal_path.read_bytes()).hexdigest(),
        },
        "frozen": frozen,
        "skipped_not_annotated": skipped,
        "n_resamples": args.resamples,
        "cot": summarize(cot_rows, cot_rows, cap),
        "cot_all_samples": {
            "n_samples": len(samples),
            "accuracy": majority[1]["accuracy"],
            "mean_total_generated": majority[1]["mean_total_generated"],
        },
        "majority_at_n": majority,
        "configs": results,
    }
    out = root / ("analysis" if args.annot == "annot" else f"analysis-{args.annot}")
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(out / "p4_replay.json", report)
    pd.concat(frames, ignore_index=True).to_parquet(out / "p4_replay_traces.parquet", index=False)
    print(_table(report))


def _table(report: dict[str, Any]) -> str:
    c = report["cot"]
    lines = [
        f"{report['run_id']}: {report['n_traces']} annotated traces, {report['n_problems']} problems",
        f"cot (replayed) acc {c['accuracy']:.4f} tok {c['mean_total_generated']:7.0f}",
    ]
    for n, m in report["majority_at_n"].items():
        lines.append(f"maj@{n:<3d} acc {m['accuracy']:.4f} tok {m['mean_total_generated']:8.0f}")
    for r in sorted(report["configs"], key=lambda r: (not r["frozen"], r["method"], r["name"])):
        b = r["vs_cot"]["all"]
        flag = " FROZEN" if r["frozen"] else ("" if r["candidate"] else " (diag)")
        lines.append(
            f"{r['method']:8s} {r['name']:26s} acc {r['accuracy']:.4f} "
            f"tok {r['mean_total_generated']:7.0f} red {r['reduction_vs_cot']:+.3f} "
            f"dacc {b['d_accuracy']:+.4f} [{b['d_accuracy_ci95'][0]:+.3f}, "
            f"{b['d_accuracy_ci95'][1]:+.3f}] fb {r['false_brake_rate']:.3f}{flag}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
