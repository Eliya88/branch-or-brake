"""Token accounting per method (spec B.6 rules 4 and 10) and GPU-hours per run (spec F).

    python -m bob.analysis.accounting

Tokens: for each benchmark, generated tokens (reasoning + probe answers + final), processed
tokens (generated + inserted probe-prompt and EAT tokens) and probe overhead (probe answer
tokens / generated). The replay side reads the frozen configuration of each method and
replayed CoT from `p4_replay.json`, the online side pools the P5 reports of the benchmark,
weighted by results. A method that ran on part of the benchmark is marked by its `runs`.
Replays and online runs use different traces, so compare within a side.

GPU-hours: from the shard manifests, as two numbers. `gpu_hours` is the time the job held
the GPU, from the start to the end of each session (model load included). `decode_hours` is
the time spent generating, which is what the P5 reports quote. Annotation has no separate
decode time. A session with no end time (killed) counts its decode time and is listed in
`n_open_sessions`. Work outside these runs' manifests (engine tests, smoke runs, superseded
canaries) is not included.

Output: `analysis/accounting.json` under the first P5 run (or `--out`).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from bob.analysis.h3_pareto import ONLINE_RUNS
from bob.analysis.p5_report import COT_LOGS
from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry

TOKEN_FIELDS = (
    "mean_g_reason",
    "mean_g_probe",
    "mean_g_final",
    "mean_total_generated",
    "mean_total_processed",
)
GEN_RUNS = ("p2-pilot-gen", "p2-math500-gen", "p2-aime-gen")
SWEEP_RUN = "row6a-branch-sweep"


def token_row(parts: Sequence[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Pools the (run, summary) parts of one method, weighted by the number of results."""
    n = sum(s["n"] for _, s in parts)
    row: dict[str, Any] = {"n": n, "runs": [r for r, _ in parts]}
    for f in ("accuracy", *TOKEN_FIELDS):
        row[f] = sum(s[f] * s["n"] for _, s in parts) / n
    row["probe_overhead"] = row["mean_g_probe"] / row["mean_total_generated"]
    row["processed_over_generated"] = row["mean_total_processed"] / row["mean_total_generated"] - 1
    return row


def replay_tokens(report: dict[str, Any]) -> dict[str, Any]:
    run = report["run_id"]
    out = {"cot": token_row([(run, report["cot"])])}
    for c in report["configs"]:
        if c["frozen"]:
            out[c["method"]] = {"config": c["name"], **token_row([(run, c)])}
    return out


def online_tokens(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    parts: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for rep in reports:
        for m, s in rep["methods"].items():
            if not s["complete"]:
                raise ValueError(f"{rep['run_id']}/{m} is incomplete")
            parts.setdefault(m, []).append((rep["run_id"], s))
    return {m: token_row(p) for m, p in parts.items()}


def gpu_time(manifests: Iterable[dict[str, Any]]) -> dict[str, Any]:
    held = decode = 0.0
    n_sessions = n_open = n_shards = 0
    has_decode = False
    gpus: set[str] = set()
    for m in manifests:
        n_shards += 1
        for s in m["sessions"]:
            n_sessions += 1
            d = s.get("wall_s", s.get("gen_wall_s"))
            if d is not None:
                has_decode = True
                decode += d
            if s.get("ended_unix") is not None:
                held += s["ended_unix"] - s["started_unix"]
            else:
                n_open += 1
                held += d or 0.0
            gpus |= {g["name"] for g in s.get("gpus", [])}
    return {
        "gpu_hours": held / 3600,
        "decode_hours": decode / 3600 if has_decode else None,
        "n_shards": n_shards,
        "n_sessions": n_sessions,
        "n_open_sessions": n_open,
        "gpus": sorted(gpus),
    }


def _manifests(d: Path) -> list[dict[str, Any]]:
    paths = sorted(d.glob("shard-*/manifest.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def gpu_table(tag: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for run in GEN_RUNS:
        root = run_root(load_registry_entry(run), tag)
        out[f"{run}/generation"] = gpu_time(_manifests(root))
        out[f"{run}/annotation"] = gpu_time(_manifests(root / "annot"))
    for run in (SWEEP_RUN, *(r for rs in ONLINE_RUNS.values() for r in rs)):
        root = run_root(load_registry_entry(run), tag)
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            if ms := _manifests(d):
                out[f"{run}/{d.name}"] = gpu_time(ms)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    def read(run: str, name: str) -> dict[str, Any]:
        p = run_root(load_registry_entry(run), args.tag) / "analysis" / name
        return json.loads(p.read_text(encoding="utf-8"))

    tokens = {
        d: {
            "replay": replay_tokens(read(COT_LOGS[d], "p4_replay.json")),
            "online": online_tokens([read(r, "p5_report.json") for r in runs]),
        }
        for d, runs in ONLINE_RUNS.items()
    }
    gpu = gpu_table(args.tag)
    total = sum(r["gpu_hours"] for r in gpu.values())
    first = next(iter(ONLINE_RUNS.values()))[0]
    out = args.out or run_root(load_registry_entry(first), args.tag) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runinfo.write_json(
        out / "accounting.json", {"tokens": tokens, "gpu": gpu, "gpu_hours_total": total}
    )
    for d, sides in tokens.items():
        for side, methods in sides.items():
            for m, r in methods.items():
                print(
                    f"{d:8s} {side:6s} {m:11s} n {r['n']:4d} acc {r['accuracy']:.4f} generated "
                    f"{r['mean_total_generated']:7.0f} processed {r['mean_total_processed']:7.0f} "
                    f"probe overhead {100 * r['probe_overhead']:.1f}%"
                )
    for k, r in gpu.items():
        dec = "" if r["decode_hours"] is None else f" (decode {r['decode_hours']:.2f})"
        flag = f" OPEN {r['n_open_sessions']}" if r["n_open_sessions"] else ""
        print(f"{k:45s} {r['gpu_hours']:6.2f} GPU-h{dec}{flag} {r['gpus']}")
    print(f"total {total:.2f} GPU-h")


if __name__ == "__main__":
    main()
