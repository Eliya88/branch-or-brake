"""Reproduce the main table and the H1-H4 tests from the released logs. CPU only, no network.

    python -m bob.analysis.reproduce            # print the tables
    python -m bob.analysis.reproduce --check    # also compare with released/main_table.json
    python -m bob.analysis.reproduce --regrade  # also grade every released answer again

Reads the files `bob.analysis.release` wrote to `released/` and runs the same functions as the
full reports (`p4_replay`, `p5_report`, `h2_pooled`, `h3_pareto`): a paired bootstrap over
problems with 10,000 resamples and a fixed seed, so the numbers match exactly.

Two CoT references appear, as in the reports. Replayed methods are compared with CoT replayed
on the same annotated traces (truncated traces get a forced final answer). Online methods and
Majority@N are compared with the mean over all logged CoT samples.

The Qwen3-8B rows are a transfer test (spec row 13): the thresholds tuned on R1-Distill, replayed
on another model's logs. They are not part of H1-H3, which were fixed for R1-Distill.

Brake + Restart (H4, docs/freeze2.md) has its own test set, the 2025-2026 contests, and runs through
the frozen `bob.analysis.restart.analyse`.

`--regrade` downloads MATH-500, AIME and the contests from the Hugging Face Hub at the pinned
revisions and grades the released CoT and online answers again. The replay file has no answers, only
per-problem means, so it is not regraded.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bob.analysis.h2_pooled import h2_tests, pool_cot, pool_runs
from bob.analysis.h3_pareto import BASELINES, h3, online_tables
from bob.analysis.p4_replay import majority_at_n
from bob.analysis.p5_report import N_RESAMPLES, cot_table, h1_flags, method_table, paired_bootstrap
from bob.analysis.restart import Sample, analyse

RELEASED = Path(__file__).resolve().parents[3] / "released"
COT, REPLAY, ONLINE = "cot.csv.gz", "replay.csv.gz", "online.csv.gz"
RESTART = "restart.csv.gz"
EXPECTED = "main_table.json"
BENCHMARKS = ("math500", "aime")
# Transfer test on a second model: logs and replays only, no online runs, not in H1-H3.
TRANSFER = "math500-qwen3"
DATASETS = {"math500": "math500", "aime": "aime", TRANSFER: "math500"}
TITLES = {
    "math500": "MATH-500",
    "aime": "AIME 2024-2025",
    TRANSFER: "MATH-500 on Qwen3-8B (transfer test)",
}
REPLAY_NAMES = {
    "ours": "Brake only (ours)",
    "deer": "DEER",
    "dynasor": "Dynasor",
    "eat": "EAT",
}
ONLINE_NAMES = {
    "brake": "Brake only (ours)",
    "bob": "Branch-or-Brake (ours)",
    "eager": "EAGer-style",
    "bob_entropy": "Ablation: entropy-only gate",
    "bob_noprune": "Ablation: no pruning, uniform vote",
}
H2_ALPHA = 0.05
Released = dict[str, pd.DataFrame]


def load(root: Path = RELEASED) -> Released:
    """The released tables. An empty answer means no answer was found."""
    text = {"problem_id": str, "extracted": str, "answer": str, "cot_answer": str}
    out = {}
    blank = {"level": [""], "fallback": [""]}
    for name in (COT, REPLAY, ONLINE, RESTART):
        df = pd.read_csv(root / name, dtype=text, keep_default_na=False, na_values=blank)
        out[name] = df
    return out


def cot_samples(data: Released, benchmark: str) -> list[dict[str, Any]]:
    df = data[COT]
    df = df[df.benchmark == benchmark]
    rows = df.assign(correct=df.correct.astype(bool), truncated=df.truncated.astype(bool)).to_dict(
        "records"
    )
    return [{**r, "extracted": r["extracted"] or None} for r in rows]


def problem_frames(data: Released) -> list[tuple[str, str, pd.DataFrame]]:
    """(run_id, benchmark, per-problem rows of every method and CoT) per online run, the shape
    of `p5_problems.parquet`."""
    out = []
    for (run_id, benchmark), g in data[ONLINE].groupby(["run_id", "benchmark"]):
        cot = cot_table(cot_samples(data, benchmark), set(g.problem_id))
        parts = [
            method_table(t.to_dict("records")).reset_index().assign(method=m)
            for m, t in g.groupby("method")
        ]
        out.append((run_id, benchmark, pd.concat([*parts, cot.reset_index().assign(method="cot")])))
    return out


def _row(
    benchmark: str, source: str, method: str, name: str, samples: str, r: dict[str, Any]
) -> dict[str, Any]:
    return {
        "benchmark": benchmark,
        "source": source,
        "method": method,
        "name": name,
        "samples": samples,
        "n_problems": r["n_problems"],
        "accuracy": r["accuracy_a"],
        "tokens": r["tokens_a"],
        "d_accuracy": r["d_accuracy"],
        "d_accuracy_ci95": r["d_accuracy_ci95"],
        "d_tokens_rel": r["d_tokens_rel"],
        "d_tokens_rel_ci95": r["d_tokens_rel_ci95"],
    }


def restart_report(data: Released, n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """The H4 report of `bob.analysis.restart`, from the released samples."""
    df = data[RESTART]
    braked: dict[str, list[Sample]] = {}
    cot: dict[str, list[Sample]] = {}
    logged = []
    for r in df.to_dict("records"):
        pid = r["problem_id"]
        fallback = None if pd.isna(r["fallback"]) else bool(r["fallback"])
        braked.setdefault(pid, []).append(
            Sample(r["answer"] or None, bool(r["correct"]), r["tokens"], fallback)
        )
        cot.setdefault(pid, []).append(
            Sample(r["cot_answer"] or None, bool(r["cot_correct"]), r["gen_tokens"], fallback)
        )
        logged.append(
            {**r, "extracted": r["extracted"] or None, "correct": bool(r["extracted_correct"])}
        )
    majority = majority_at_n(logged, range(1, min(len(v) for v in braked.values()) + 1))
    report = {"n_problems": len(braked), "n_samples": len(df)}
    report |= analyse(braked, cot, majority, n_resamples=n_resamples)
    report["by_contest"] = {
        g: analyse(
            {q: v for q, v in braked.items() if q.startswith(g + "/")},
            {q: v for q, v in cot.items() if q.startswith(g + "/")},
            {n: t[t.index.str.startswith(g + "/")] for n, t in majority.items()},
            n_resamples=1,  # only the means are reported
        )["table"]
        for g in sorted({pid.split("/")[0] for pid in braked})
    }
    return report


def reproduce(data: Released, n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    frames = problem_frames(data)
    methods = pool_runs([(b, f[f.method != "cot"]) for _, b, f in frames])
    cot_all = pool_cot([(b, f[f.method == "cot"]) for _, b, f in frames])
    h2 = h2_tests(methods, n_resamples, cot_all)

    table: list[dict[str, Any]] = []
    h3_out: dict[str, Any] = {}
    brake_vs_deer: dict[str, Any] = {}
    for b in DATASETS:
        rp = data[REPLAY][data[REPLAY].benchmark == b]
        replays = {k: g.set_index("problem_id") for k, g in rp.groupby(["method", "config"])}
        frozen = set(
            rp.loc[rp.frozen == 1, ["method", "config"]].itertuples(index=False, name=None)
        )
        cot = replays["cot", "cot"]
        per = f"{int(cot.n_traces.max())} traces"
        self_cmp = paired_bootstrap(cot, cot, n_resamples)
        table.append(_row(b, "replay", "cot", "CoT", per, self_cmp))
        for m, name in REPLAY_NAMES.items():
            for key in sorted(k for k in frozen if k[0] == m):
                r = paired_bootstrap(replays[key], cot, n_resamples)
                table.append(_row(b, "replay", m, name, per, r))

        ours, deer = (next(k for k in frozen if k[0] == m) for m in ("ours", "deer"))
        brake_vs_deer[b] = paired_bootstrap(replays[ours], replays[deer], n_resamples)

        samples = cot_samples(data, b)
        k = len(samples) // len({s["problem_id"] for s in samples})
        ns = sorted({1, *[2**i for i in range(1, int(math.log2(k)) + 1)], k})
        maj = majority_at_n(samples, ns)
        for n, t in maj.items():
            r = paired_bootstrap(t, maj[1], n_resamples)
            name = "CoT (all samples)" if n == 1 else f"Majority@{n}"
            table.append(_row(b, "logs", f"majority@{n}", name, f"{k} samples", r))
        if b not in BENCHMARKS:
            continue

        online = data[ONLINE][data[ONLINE].benchmark == b]
        for m, name in ONLINE_NAMES.items():
            if m not in set(online.method):
                continue
            n_seeds = online.loc[online.method == m, "seed"].nunique()
            seeds = f"{n_seeds} seed{'s' if n_seeds > 1 else ''}"
            levels = sorted(online.loc[online.method == m, "level"].dropna().unique())
            if len(levels) < online.level.nunique():
                name += f", levels {int(levels[0])}-{int(levels[-1])} only"
            table.append(_row(b, "online", m, name, seeds, h2[b]["vs_cot"][m]))

        # Same baseline points as h3_pareto: every replayed configuration, Majority@N, and the
        # online baselines that ran on every run of the benchmark.
        tabs = online_tables([f for _, fb, f in frames if fb == b])
        points: dict[str, Any] = {
            f"replay {m} {c}{' (frozen)' if (m, c) in frozen and m != 'cot' else ''}": t[
                ["correct", "total_generated"]
            ]
            for (m, c), t in replays.items()
        }
        points |= {
            f"Majority@{n}": (float(t.correct.mean()), float(t.total_generated.mean()))
            for n, t in maj.items()
        }
        points |= {f"online {m}": tabs[m] for m in BASELINES if m in tabs}
        r = h3(tabs["bob"], points, n_resamples)
        h3_out[b] = {
            **{x: r[x] for x in ("n_points", "n_dominating", "supported")},
            "dominating": [d["point"] for d in r["dominating"]],
        }

    h1 = h2["math500"]["vs_cot"]["bob"]
    flags = h1_flags(h1) or {}
    pair = h2["pooled"]["bob-brake"]
    return {
        "n_resamples": n_resamples,
        "table": table,
        "h1": {
            **{k: v for k, v in h1.items() if k != "h1_flags"},
            "supported": all(flags.values()),
        },
        "h2": {
            **pair,
            "supported": pair["d_accuracy"] > 0 and pair["p_one_sided"] < H2_ALPHA,
        },
        "h3": {"benchmarks": h3_out, "supported": all(r["supported"] for r in h3_out.values())},
        "brake_vs_deer": brake_vs_deer,
        "h4": restart_report(data, n_resamples),
    }


def diff(a: Any, b: Any, path: str = "", tol: float = 1e-9) -> list[str]:
    """Where two JSON values differ, with a float tolerance."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: only on one side" for k in sorted(set(a) ^ set(b))]
        return out + [x for k in a if k in b for x in diff(a[k], b[k], f"{path}/{k}", tol)]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        pairs = enumerate(zip(a, b, strict=True))
        return [x for i, (u, v) in pairs for x in diff(u, v, f"{path}[{i}]", tol)]
    if isinstance(a, float) or isinstance(b, float):
        same = math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    else:
        same = a == b
    return [] if same else [f"{path}: {a!r} != {b!r}"]


def regrade(data: Released, workers: int) -> dict[str, dict[str, int]]:
    """Grade the released answers against freshly downloaded gold answers."""
    from bob.data.loaders import load as load_dataset
    from bob.grading.grader import Grader

    sets = {**DATASETS, "contests": "contests"}
    gold = {b: {p.problem_id: p.gold for p in load_dataset(d)} for b, d in sets.items()}
    contests = data[RESTART].assign(benchmark="contests", correct=data[RESTART].extracted_correct)
    out = {}
    for name, col, df in (
        (COT, "extracted", data[COT]),
        (ONLINE, "answer", data[ONLINE]),
        (RESTART, "extracted", contests),
    ):
        # `extracted` is the inside of the last box. The online answer keeps its box.
        wrap = "\\boxed{%s}" if col == "extracted" else "%s"
        pairs = [
            (wrap % a if a else "", gold[b][p])
            for a, b, p in zip(df[col], df.benchmark, df.problem_id, strict=True)
        ]
        with Grader(workers) as g:
            got = [r.correct is True for r in g.grade_many(pairs)]
        changed = sum(x != bool(y) for x, y in zip(got, df.correct, strict=True))
        out[name] = {"n": len(df), "changed": changed}
    return out


def restart_markdown(r: dict[str, Any]) -> list[str]:
    names = {
        "majority@1": "CoT",
        "brake": "Brake only (ours)",
        "restart": "Brake + Restart (ours)",
        "restart_on_cot": "Same rule on full CoT",
        **{f"majority@{n}": f"Majority@{n}" for n in (2, 3, 4)},
    }
    lines = [
        f"### 2025-2026 contests, {r['n_problems']} problems, {r['n_samples']} samples",
        "",
        "| Method | Accuracy | Mean tokens | Tokens vs CoT |",
        "|---|---|---|---|",
    ]
    for key, name in names.items():
        t = r["table"][key]
        lines.append(
            f"| {name} | {100 * t['accuracy']:.1f}% | {t['tokens']:,.0f} "
            f"| {t['tokens_vs_cot']:.2f}x |"
        )
    return [*lines, ""]


def markdown(result: dict[str, Any]) -> str:
    lines = []
    for b, title in TITLES.items():
        lines += [
            f"### {title}",
            "",
            "| Method | Source | Problems | Accuracy | Mean tokens | Accuracy vs CoT (pp) | Tokens vs CoT |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in result["table"]:
            if r["benchmark"] != b:
                continue
            ref = r["method"] in ("cot", "majority@1")
            lo, hi = (100 * x for x in r["d_accuracy_ci95"])
            d_acc = "reference" if ref else f"{100 * r['d_accuracy']:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            d_tok = "reference" if ref else f"{100 * r['d_tokens_rel']:+.1f}%"
            lines.append(
                f"| {r['name']} | {r['source']}, {r['samples']} | {r['n_problems']} "
                f"| {100 * r['accuracy']:.1f}% | {r['tokens']:,.0f} | {d_acc} | {d_tok} |"
            )
        lines.append("")
    lines += restart_markdown(result["h4"])
    h1, h2, h3_ = result["h1"], result["h2"], result["h3"]

    def verdict(r: dict[str, Any]) -> str:
        return "supported" if r["supported"] else "not supported"

    def ci(r: dict[str, Any]) -> str:
        lo, hi = (100 * x for x in r["d_accuracy_ci95"])
        return f"{100 * r['d_accuracy']:+.1f} pp [{lo:+.1f}, {hi:+.1f}]"

    dom = ", ".join(
        f"{x['n_dominating']} of {x['n_points']} points on {TITLES[b]}"
        for b, x in h3_["benchmarks"].items()
    )
    lines += [
        (
            f"- H1 {verdict(h1)}: Branch-or-Brake vs CoT on MATH-500, accuracy {ci(h1)}, "
            f"tokens {100 * h1['d_tokens_rel']:+.1f}%"
        ),
        (
            f"- H2 {verdict(h2)}: Branch-or-Brake vs brake only on {h2['n_problems']} problems, "
            f"accuracy {ci(h2)}, one-sided p = {h2['p_one_sided']:.2f}, "
            f"tokens {100 * h2['d_tokens_rel']:+.0f}%"
        ),
        f"- H3 {verdict(h3_)}: baselines that dominate Branch-or-Brake: {dom}",
    ]
    h4 = result["h4"]
    lines.append(
        f"- H4 {'supported' if h4['H4_supported'] else 'not supported'}: Brake + Restart on "
        f"{h4['n_problems']} contest problems, accuracy {ci(h4['H4a_vs_brake'])} vs brake only, "
        f"{ci(h4['H4b_vs_majority_equal_tokens'])} vs Majority@N at equal tokens"
    )
    lines += [
        f"- Replayed brake vs DEER on {TITLES[b]}: accuracy {ci(r)}, "
        f"tokens {100 * r['d_tokens_rel']:+.1f}%"
        for b, r in result["brake_vs_deer"].items()
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=RELEASED)
    ap.add_argument("--check", action="store_true", help="exit 1 if a number differs")
    ap.add_argument("--regrade", action="store_true", help="grade the answers again (network)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    data = load(args.data)
    # Through JSON, so both sides of --check have the same types.
    result = json.loads(json.dumps(reproduce(data)))
    print(markdown(result))
    failed = False
    if args.check:
        expected = json.loads((args.data / EXPECTED).read_text(encoding="utf-8"))
        bad = diff(result, expected)
        print(f"\ncheck: {'OK, every number matches' if not bad else f'{len(bad)} differences'}")
        print("\n".join(bad[:20]))
        failed |= bool(bad)
    if args.regrade:
        for name, r in regrade(data, args.workers).items():
            print(f"regrade {name}: {r['changed']} of {r['n']} answers graded differently")
            failed |= r["changed"] > 0
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
