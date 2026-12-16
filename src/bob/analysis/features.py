"""P3 checkpoint feature tables (spec P3, E Objective 2).

    python -m bob.analysis.features --gen-run-id p2-pilot-gen [--workers 4]
    python -m bob.analysis.features --gen-run-id p2-math500-gen --center-from p2-pilot-gen

Flattens one annotated run into two parquet tables under `<tag>/analysis/`:

* `checkpoints.parquet`: one row per logged position (detector checkpoints and the 128-token
  grid) with the logged signals, raw drift per candidate layer, mean-centered drift per
  layer, the probe fields per template, the graded probe label (from
  `labels/probe_labels.jsonl`) and the Objective 2 targets.
* `traces.parquet`: one row per annotated trace with level, length, finish flag and the
  graded final and forced answers.

Mean-centered drift subtracts, per layer, the token-weighted mean hidden state of the
pilot (spec B.4: anisotropy compresses raw cosines). The pilot run computes the center
and saves it to `analysis/center.npz`. Test runs load the pilot's center
(`--center-from`), so nothing about them shapes it.

Targets, per template, over detector checkpoints only (the positions the controller
sees), in position order within a trace:

* `y1_<t>`: the probe is correct here and at every later detector checkpoint (safe to stop).
* `y2_<t>`: the next detector checkpoint's answer differs (instability). Answers are compared
  as the controller sees them: an invalid probe (no box, empty or hedged) counts as no
  answer, so valid -> invalid and invalid -> valid are changes. Missing when both probes
  are invalid (nothing to compare) and at the last detector checkpoint.

These tables hold labels, so they are analysis-only. The controller and replay code never
read them (T6).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bob.orchestration import runinfo
from bob.orchestration.annotate_run import trace_name
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry
from bob.signals.drift import drifts_from_sums, merge_segments

KEY = ("problem_id", "seed", "sample_idx")
PROBE_FIELDS = (
    "normalized",
    "conf_geo",
    "conf_min",
    "hedge",
    "think_close",
    "answer_tokens",
    "tokens",
    "prompt_tokens",
)


def annotation_files(annot_root: Path) -> list[Path]:
    return sorted(p for p in annot_root.glob("shard-*/*.json") if p.name != "manifest.json")


def center_sums(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, int]:
    """Per-layer sum of hidden states over the whole trace, and its token count."""
    return arrays["seg_sums"].astype(np.float64).sum(axis=0), int(arrays["seg_counts"].sum())


def centered_drift(
    data: dict[str, Any], arrays: dict[str, np.ndarray], center: np.ndarray
) -> dict[int, dict[int, float]]:
    """Mean-centered drift at each detector checkpoint, per logged layer.

    Uses the same detector segmentation as the logged raw drift (annotate.py), so the two
    differ only by the centering. `center` is [n_layers, hidden] in `meta.layers` order.
    """
    layers = data["meta"]["layers"]
    det = [c["position"] for c in data["checkpoints"] if c["is_detector"]]
    if not det:
        return {layer: {} for layer in layers}
    sums, counts = merge_segments(
        arrays["seg_sums"], arrays["seg_counts"], det, list(arrays["seg_bounds"])
    )
    return {
        layer: dict(zip(det, drifts_from_sums(sums[:, li], counts, center[li]), strict=True))
        for li, layer in enumerate(layers)
    }


def _valid(p: dict[str, Any]) -> bool:
    return p.get("answer") is not None and bool(p.get("normalized")) and not p.get("hedge")


def checkpoint_rows(
    data: dict[str, Any],
    arrays: dict[str, np.ndarray] | None,
    labels: dict[tuple, bool],
    center: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Feature rows of one trace. `labels` maps (*KEY, position, template) to correctness."""
    meta = data["meta"]
    key = tuple(meta[k] for k in KEY)
    layers = meta["layers"]
    templates = meta["templates"]
    cdrift = centered_drift(data, arrays, center) if center is not None else None
    rows = []
    for c in data["checkpoints"]:
        p = c["position"]
        row: dict[str, Any] = dict(zip(KEY, key, strict=True))
        row |= {
            "position": p,
            "detected_at": c["detected_at"],
            "checkpoint_idx": c["checkpoint_idx"],
            "trigger": c["trigger"],
            "is_detector": c["is_detector"],
            "is_grid": c["is_grid"],
            "segment_tokens": c["segment_tokens"],
            "group_conf": c["group_conf"],
            "eat": c["eat"],
        }
        for stat, v in (c["entropy"] or {}).items():
            row[f"ent_{stat}"] = v
        for layer in layers:
            raw = c["drift"].get(str(layer)) if c["drift"] else None
            row[f"drift_L{layer}"] = np.nan if raw is None else raw
            if cdrift is not None:
                row[f"cdrift_L{layer}"] = (
                    cdrift[layer].get(p, np.nan) if c["is_detector"] else np.nan
                )
        for t in templates:
            pr = c["probes"][t]
            for f in PROBE_FIELDS:
                row[f"{t}_{f}"] = pr.get(f)
            row[f"{t}_valid"] = _valid(pr)
            row[f"{t}_correct"] = labels.get((*key, p, t))
        rows.append(row)
    add_targets(rows, templates)
    return rows


def add_targets(rows: list[dict[str, Any]], templates: Sequence[str]) -> None:
    """Fill y1_<t> and y2_<t> in place over the detector rows of one trace."""
    det = [r for r in rows if r["is_detector"]]
    for r in rows:
        for t in templates:
            r[f"y1_{t}"] = None
            r[f"y2_{t}"] = None
    for t in templates:
        later_all = True
        for i in range(len(det) - 1, -1, -1):
            r = det[i]
            ok = r[f"{t}_correct"]
            if ok is None:
                later_all = None
            elif later_all is not None:
                later_all = bool(ok) and later_all
            r[f"y1_{t}"] = later_all
            if i + 1 < len(det):
                a, b = _seen_answer(r, t), _seen_answer(det[i + 1], t)
                r[f"y2_{t}"] = None if a is None and b is None else a != b


def _seen_answer(row: dict[str, Any], t: str) -> str | None:
    """The answer the controller's stability count sees: None for an invalid probe."""
    return row[f"{t}_normalized"] if row.get(f"{t}_valid", True) else None


def trace_row(
    data: dict[str, Any], sample: dict[str, Any] | None, labels: dict[tuple, bool]
) -> dict[str, Any]:
    meta = data["meta"]
    key = tuple(meta[k] for k in KEY)
    forced = meta.get("forced")
    return {
        **dict(zip(KEY, key, strict=True)),
        "level": (sample or {}).get("level"),
        "subject": (sample or {}).get("subject"),
        "gen_tokens": meta["gen_tokens"],
        "think_close_pos": meta.get("think_close_pos"),
        "finished": meta["finished"],
        "correct": (sample or {}).get("correct"),
        "forced_correct": labels.get((*key, meta["gen_tokens"], "forced")) if forced else None,
        "n_detector": sum(c["is_detector"] for c in data["checkpoints"]),
        "n_positions": len(data["checkpoints"]),
    }


def load_labels(path: Path) -> dict[tuple, bool]:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run p2_audit with grading first")
    return {
        (r["problem_id"], r["seed"], r["sample_idx"], r["position"], r["template"]): r["correct"]
        for r in runinfo.read_jsonl(path)
    }


def _load(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    with np.load(path.with_suffix(".npz")) as z:
        arrays = {k: z[k] for k in ("seg_sums", "seg_counts", "seg_bounds")}
    return data, arrays


def _center_part(paths: Sequence[Path]) -> tuple[np.ndarray, int]:
    total, n = None, 0
    for path in paths:
        _, arrays = _load(path)
        s, c = center_sums(arrays)
        total = s if total is None else total + s
        n += c
    return total, n


def _rows_part(args) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths, labels, center, samples = args
    cps, traces = [], []
    for path in paths:
        data, arrays = _load(path)
        cps += checkpoint_rows(data, arrays, labels, center)
        traces.append(trace_row(data, samples.get(path.stem), labels))
    return cps, traces


def _chunks(items: Sequence[Any], n: int) -> list[Sequence[Any]]:
    n = max(1, min(n, len(items)))
    return [items[i::n] for i in range(n)]


def compute_center(paths: Sequence[Path], workers: int) -> np.ndarray:
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_center_part, _chunks(paths, workers * 4)))
    total = sum(p[0] for p in parts)
    n = sum(p[1] for p in parts)
    return total / n


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen-run-id", required=True)
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--annot", default="annot")
    ap.add_argument(
        "--center-from",
        default=None,
        help="run whose analysis/center.npz to use. Omit to compute it from this run (pilot)",
    )
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.gen_run_id)
    root = run_root(cfg, args.tag)
    out = root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    paths = annotation_files(root / args.annot)
    if not paths:
        raise SystemExit(f"no annotation files under {root / args.annot}")

    if args.center_from:
        src = run_root(load_registry_entry(args.center_from), args.tag) / "analysis/center.npz"
        with np.load(src) as z:
            center, center_layers = z["center"], list(z["layers"])
    else:
        center = compute_center(paths, args.workers)
        center_layers = json.loads(paths[0].read_text(encoding="utf-8"))["meta"]["layers"]
        np.savez(out / "center.npz", center=center, layers=np.asarray(center_layers))
    layers = json.loads(paths[0].read_text(encoding="utf-8"))["meta"]["layers"]
    if list(center_layers) != list(layers):
        raise ValueError(f"center layers {center_layers} differ from run layers {layers}")

    labels = load_labels(root / "labels/probe_labels.jsonl")
    samples = {
        trace_name(s): {k: s.get(k) for k in ("level", "subject", "correct")}
        for d in sorted(root.glob("shard-*"))
        for s in runinfo.read_jsonl(d / "samples.jsonl")
    }
    jobs = [(chunk, labels, center, samples) for chunk in _chunks(paths, args.workers * 4)]
    cps, traces = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for c, t in ex.map(_rows_part, jobs):
            cps += c
            traces += t
    cp_df = to_frame(cps).sort_values([*KEY, "position"], ignore_index=True)
    tr_df = to_frame(traces).sort_values(list(KEY), ignore_index=True)
    cp_df.to_parquet(out / "checkpoints.parquet", index=False)
    tr_df.to_parquet(out / "traces.parquet", index=False)

    det = cp_df[cp_df.is_detector]
    summary = {
        "run_id": cfg.run_id,
        "center_from": args.center_from or cfg.run_id,
        "n_traces": len(tr_df),
        "n_positions": len(cp_df),
        "n_detector": len(det),
        "missing_labels": int(sum(cp_df[f"{t}_correct"].isna().sum() for t in _templates(cp_df))),
        "trace_accuracy": float(tr_df.correct.mean()),
        "y1_rate": {t: float(det[f"y1_{t}"].mean()) for t in _templates(cp_df)},
        "y2_rate": {t: float(det[f"y2_{t}"].dropna().mean()) for t in _templates(cp_df)},
    }
    runinfo.write_json(out / "features_summary.json", summary)
    print(json.dumps(summary, indent=1))


def to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """DataFrame with label and target columns as float (1/0, NaN where missing)."""
    df = pd.DataFrame(rows)
    for c in df.columns:
        if c.endswith("correct") or c.startswith(("y1_", "y2_")):
            df[c] = df[c].astype(float)
    return df


def _templates(df: pd.DataFrame) -> list[str]:
    return [c[: -len("_correct")] for c in df.columns if c.endswith("_correct")]


if __name__ == "__main__":
    main()
