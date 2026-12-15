"""P2 exit checks and label tables (spec P2 exit, B.5, C.6).

    python -m bob.analysis.p2_audit --gen-run-id p2-math500-gen [--tag main] [--annot annot]

1. Coverage and schema: every trace the annotation should cover (per the shard manifests'
   `samples_per_problem`) has a .json and .npz that pass `validate_trace`. Exit gate:
   at least 98% annotated, no schema error, and the merged P-Gen summary (written by
   `generate --merge`) reports no missing generation.
2. Probe labels: every logged probe answer is graded against the gold answer and written
   to `<tag>/labels/probe_labels.jsonl`. This table lives apart from the annotation logs,
   so the controller and the replay code never read correctness (T6, spec "labels table").
3. Split answers: counts final answers spread over several boxes after `</think>` (the P0
   multi-answer case), for the hand audit.

Writes `<tag>/labels/p2_audit.json` with the numbers.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bob.grading.extract import _matching_brace
from bob.orchestration import runinfo
from bob.orchestration.annotate_run import iter_generations, select_traces, trace_name
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry

GATE = 0.98
META_KEYS = ("prompt_tokens", "gen_tokens", "finished", "layers", "templates", "timing")
CP_KEYS = (
    "position",
    "detected_at",
    "trigger",
    "is_detector",
    "is_grid",
    "segment_tokens",
    "entropy",
    "group_conf",
    "drift",
    "probes",
    "eat",
)
NPZ_KEYS = ("gen_ids", "entropy", "conf", "logprob", "seg_bounds", "seg_counts", "seg_sums")


def validate_trace(data: dict[str, Any], arrays: dict[str, np.ndarray]) -> list[str]:
    """Schema problems of one annotated trace ([] if none)."""
    errs: list[str] = []
    meta, cps = data.get("meta", {}), data.get("checkpoints")
    errs += [f"meta.{k} missing" for k in META_KEYS if k not in meta]
    if not isinstance(cps, list):
        return [*errs, "checkpoints missing"]
    for c in cps:
        missing = [k for k in CP_KEYS if k not in c]
        if missing:
            errs.append(f"checkpoint {c.get('position')}: missing {missing}")
            break
    errs += [f"npz.{k} missing" for k in NPZ_KEYS if k not in arrays]
    if errs:
        return errs
    n = meta["gen_tokens"]
    pos = [c["position"] for c in cps]
    if pos != sorted(set(pos)) or (pos and not (0 < pos[0] and pos[-1] <= n)):
        errs.append("positions not strictly increasing inside the trace")
    for k in ("gen_ids", "entropy", "conf", "logprob"):
        if len(arrays[k]) != n:
            errs.append(f"npz.{k} has {len(arrays[k])} entries, trace has {n} tokens")
    if int(arrays["seg_counts"].sum()) != n:
        errs.append("segment counts do not add up to the trace length")
    if arrays["seg_sums"].shape[:2] != (len(arrays["seg_bounds"]), len(meta["layers"])):
        errs.append("seg_sums shape does not match bounds x layers")
    if not np.isfinite(arrays["seg_sums"]).all():
        errs.append("non-finite hidden-state sums")
    templates = set(meta["templates"])
    if any(set(c["probes"]) != templates for c in cps):
        errs.append("a checkpoint lacks a probe template")
    if not meta["finished"] and meta.get("forced") is None:
        errs.append("unfinished trace without a forced answer")
    return errs


def boxes(text: str) -> list[str]:
    """Contents of every `\\boxed{...}` in `text`, in order."""
    out, i = [], 0
    while (i := text.find("\\boxed{", i)) != -1:
        open_idx = i + len("\\boxed")
        close = _matching_brace(text, open_idx)
        if close is None:
            break
        out.append(text[open_idx + 1 : close].strip())
        i = close + 1
    return out


def split_answer(text: str) -> bool:
    """True if the final answer (after `</think>`) has several boxes with different content."""
    tail = text.split("</think>", 1)[1] if "</think>" in text else ""
    return len(set(boxes(tail))) > 1


def _annotation_files(annot_root: Path) -> dict[str, Path]:
    return {p.stem: p for p in annot_root.glob("shard-*/*.json") if p.name != "manifest.json"}


def _expected(root: Path, annot_root: Path) -> tuple[list[dict[str, Any]], int | None]:
    settings = [
        json.loads(m.read_text(encoding="utf-8"))["settings"]
        for m in annot_root.glob("shard-*/manifest.json")
    ]
    spp = {s["samples_per_problem"] for s in settings}
    if len(spp) > 1:
        raise ValueError(f"shards disagree on samples_per_problem: {spp}")
    per_problem = spp.pop() if spp else None
    traces = select_traces(list(iter_generations(root)), per_problem)
    return [t for t in traces if t["gen_tokens"] > 0], per_problem


def probe_label_rows(data: dict[str, Any]) -> Iterable[tuple[dict[str, Any], str]]:
    meta = data["meta"]
    key = {k: meta.get(k) for k in ("problem_id", "seed", "sample_idx")}
    for c in data["checkpoints"]:
        for template, p in c["probes"].items():
            row = {**key, "position": c["position"], "template": template}
            yield row, p.get("answer") or ""
    if meta.get("forced"):
        yield (
            {**key, "position": meta["gen_tokens"], "template": "forced"},
            (meta["forced"].get("answer") or ""),
        )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen-run-id", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--annot", default="annot", help="annotation folder under the tag")
    ap.add_argument("--no-labels", action="store_true", help="skip grading the probes")
    ap.add_argument("--grader-workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.gen_run_id)
    root = run_root(cfg, args.tag)
    annot_root = root / args.annot
    out_dir = root / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)

    expected, per_problem = _expected(root, annot_root)
    files = _annotation_files(annot_root)
    errors: dict[str, list[str]] = {}
    annotated = []
    for t in expected:
        name = trace_name(t)
        path = files.get(name)
        if path is None or not path.with_suffix(".npz").exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as z:
            errs = validate_trace(data, dict(z))
        if errs:
            errors[name] = errs
        annotated.append((t, data))
    coverage = len(annotated) / len(expected) if expected else 0.0
    # Coverage only counts traces that exist. The merged P-Gen summary says whether
    # generation itself is complete (`generate --merge` writes it).
    gen_summary = root / "summary.json"
    gen_missing = (
        json.loads(gen_summary.read_text(encoding="utf-8")).get("n_missing")
        if gen_summary.exists()
        else None
    )

    samples = [
        s for d in sorted(root.glob("shard-*")) for s in runinfo.read_jsonl(d / "samples.jsonl")
    ]
    n_split = sum(split_answer(s["text"]) for s in samples)
    split_wrong = sum(split_answer(s["text"]) and not s["correct"] for s in samples)

    label_stats = None
    if not args.no_labels and annotated:
        from bob.grading.grader import Grader

        rows, preds, golds = [], [], []
        for t, data in annotated:
            for row, answer in probe_label_rows(data):
                rows.append(row)
                preds.append(answer)
                golds.append(t["gold"])
        with Grader(workers=args.grader_workers) as g:
            results = g.grade_many(zip(preds, golds, strict=True))
        tmp = out_dir / "probe_labels.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as fh:
            for row, r in zip(rows, results, strict=True):
                rec = {**row, "correct": r.correct, "grade_status": r.status}
                fh.write(json.dumps(rec) + "\n")
        tmp.replace(out_dir / "probe_labels.jsonl")
        label_stats = {
            "n_probes": len(rows),
            "probe_accuracy": sum(r.correct for r in results) / len(results) if results else None,
        }

    report = {
        "run_id": cfg.run_id,
        "samples_per_problem": per_problem,
        "n_expected": len(expected),
        "n_annotated": len(annotated),
        "coverage": coverage,
        "n_schema_errors": len(errors),
        "schema_errors": dict(list(errors.items())[:50]),
        "gen_n_missing": gen_missing,
        "gate_passed": coverage >= GATE and not errors and gen_missing == 0,
        "n_samples": len(samples),
        "split_final_answers": n_split,
        "split_final_answers_graded_wrong": split_wrong,
        "probe_labels": label_stats,
    }
    runinfo.write_json(out_dir / "p2_audit.json", report)
    keys = (
        "n_expected",
        "n_annotated",
        "coverage",
        "n_schema_errors",
        "gen_n_missing",
        "gate_passed",
    )
    print({k: report[k] for k in keys})
    print("split final answers:", n_split, "of", len(samples), "| probe labels:", label_stats)


if __name__ == "__main__":
    main()
