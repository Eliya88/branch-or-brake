"""P3 brake calibration on the pilot (spec P3, C.8, B.6).

    python -m bob.analysis.calibrate --gen-run-id p2-pilot-gen [--workers 4]

Replays every brake-only method over the pilot annotation logs with a small threshold grid
(at most 24 candidate configurations per method) and picks, per method, the configuration
with the fewest mean total generated tokens among those whose accuracy is at least plain
CoT accuracy minus 1 point. If none qualifies the method reports that and its most
accurate configuration.

Methods (all through `bob.replay`, so the same controller code as the online loop):

* `ours`: the B.4 brake rule, deer probe. Passes 1 and 2 (Dec 16) found that every drift
  arm lowers accuracy, so pass 3 has no drift arm and tests three probe schedules (24):
  - `det`: detector checkpoints, K {2, 3} x lambda_c {0.995, 0.998} x g {64, 128} (8).
  - `det+tc`: the same, and the probe must also close `</think>` (DEER's gate, charged the
    full probe tokens), K {1, 2} x lambda_c {0.995, 0.998} x g {64, 128} (8).
  - `wait`: probes only at "Wait" transitions, K 2, lambda_c {0.99, 0.995, 0.998, 0.999},
    with and without the `</think>` gate (8).
  One diagnostic configuration keeps the drift arm as the spec first wrote it (drift < p25
  of the pilot's mean-centered drift at `--layer`, m = 2). It is reported but never chosen.
* `deer`: a deer probe at every "Wait" / "But wait" transition, stop when the probe also
  closes `</think>` and its confidence >= lambda (12 values, 0.99 to 0.9999). Charged the
  full probe tokens.
* `dynasor`: a probe every 128 tokens (the logged grid), stop after `patience` identical
  valid answers in a row (6-16). Deer wording, because the test runs log only that one. The
  dynasor wording is replayed on the pilot as a sensitivity check (not a candidate).
* `eat`: EAT at every logged position, alpha {0.1, 0.2, 0.3} x 8 delta values.

Accuracy uses graded labels, looked up by where each answer came from: a probe answer by
(position, template) in `labels/probe_labels.jsonl`, an EOS answer by the trace's own
grade, a budget stop by the forced-answer label. Labels are read here, never in replay.

Output, under `<run>/main/analysis/`: `calibration.json` (every configuration's metrics and
the choice per method) and `calibration_traces.parquet` (one row per trace and
configuration).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bob.analysis.features import KEY, annotation_files, centered_drift, load_labels
from bob.controller.baselines import EatParams
from bob.controller.policy import BrakeParams
from bob.orchestration import runinfo
from bob.orchestration.annotate_run import trace_name
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry
from bob.replay.replay import is_detector, replay, replay_eat

ACC_MARGIN = 0.01  # accuracy >= CoT accuracy - 1 point
MAX_CONFIGS = 24
DRIFT_M = 2
OURS_LAMBDAS = (0.995, 0.998)
OURS_SPACING = (64, 128)
OURS_DET_K = (2, 3)
OURS_TC_K = (1, 2)
OURS_WAIT_K = 2
OURS_WAIT_LAMBDAS = (0.99, 0.995, 0.998, 0.999)
DEER_LAMBDAS = (
    0.99,
    0.993,
    0.995,
    0.996,
    0.997,
    0.998,
    0.9985,
    0.999,
    0.9993,
    0.9995,
    0.9997,
    0.9999,
)
DYNASOR_PATIENCE = (6, 7, 8, 9, 10, 12, 14, 16)
EAT_ALPHAS = (0.1, 0.2, 0.3)
EAT_DELTAS = tuple(float(x) for x in np.logspace(-5, -1, 8))
DEER_WORDS = ("Wait", "But wait")


def is_wait(rec: dict[str, Any]) -> bool:
    return (
        rec["is_detector"]
        and rec["trigger"] == "transition"
        and (rec["trigger_text"].strip() in DEER_WORDS)
    )


def is_grid(rec: dict[str, Any]) -> bool:
    return rec["is_grid"]


SELECTORS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "detector": is_detector,
    "wait": is_wait,
    "grid": is_grid,
}


@dataclass(frozen=True)
class Config:
    method: str
    name: str
    params: BrakeParams | EatParams | None
    select: str = "detector"
    candidate: bool = True
    note: str = ""


@dataclass
class Trace:
    meta: dict[str, Any]
    records: list[dict[str, Any]]
    correct: bool | None  # grade of the trace's own final answer (EOS)
    labels: dict[tuple[int, str], bool] = field(default_factory=dict)  # (position, template)


# ---------------------------------------------------------------- loading


def trace_from_annotation(
    data: dict[str, Any],
    arrays: dict[str, np.ndarray],
    center: np.ndarray | None,
    layer: int,
    labels: dict[tuple[int, str], bool],
    correct: bool | None,
) -> Trace:
    """Light replay records with mean-centered drift at `layer` as the record's drift.
    `labels` are this trace's, keyed by (position, template). Without a `center` the drift is
    left out (None)."""
    meta = data["meta"]
    cdrift = {} if center is None else centered_drift(data, arrays, center)[layer]
    records = []
    for c in data["checkpoints"]:
        d = cdrift.get(c["position"]) if c["is_detector"] else None
        records.append(
            {
                "position": c["position"],
                "detected_at": c["detected_at"],
                "is_detector": c["is_detector"],
                "is_grid": c["is_grid"],
                "trigger": c["trigger"],
                "trigger_text": c["trigger_text"],
                "eat": c["eat"],
                "drift": None if d is None or math.isnan(d) else float(d),
                "probes": c["probes"],
            }
        )
    small_meta = {
        k: meta.get(k)
        for k in (*KEY, "gen_tokens", "finished", "think_close_pos", "text", "forced")
    }
    return Trace(small_meta, records, correct, labels)


def _labels_by_trace(path: Path) -> dict[tuple, dict[tuple[int, str], bool]]:
    out: dict[tuple, dict[tuple[int, str], bool]] = {}
    for (*k, pos, t), ok in load_labels(path).items():
        out.setdefault(tuple(k), {})[(pos, t)] = ok
    return out


def _load_part(args) -> list[Trace]:
    paths, center, layer, labels, correct = args
    out = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as z:
            arrays = {k: z[k] for k in ("seg_sums", "seg_counts", "seg_bounds")}
        key = tuple(data["meta"][k] for k in KEY)
        out.append(
            trace_from_annotation(
                data, arrays, center, layer, labels.get(key, {}), correct.get(path.stem)
            )
        )
    return out


# ---------------------------------------------------------------- grids


def drift_stats(traces: Sequence[Trace], alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Drift and its EMA (as `SignalTracker` keeps it) over all detector checkpoints."""
    raw, ema = [], []
    for tr in traces:
        m = None
        for r in tr.records:
            d = r["drift"] if r["is_detector"] else None
            if d is None:
                continue
            m = d if m is None else m + alpha * (d - m)
            raw.append(d)
            ema.append(m)
    return np.asarray(raw), np.asarray(ema)


def build_configs(traces: Sequence[Trace]) -> tuple[list[Config], dict[str, float]]:
    alpha = BrakeParams().drift_ema_alpha
    raw, ema = drift_stats(traces, alpha)
    thr = {
        "drift_p75": float(np.percentile(raw, 75)),
        "drift_p25": float(np.percentile(raw, 25)),
        "drift_ema_p75": float(np.percentile(ema, 75)),
        "drift_ema_alpha": alpha,
    }
    configs: list[Config] = []
    for tc, ks in ((False, OURS_DET_K), (True, OURS_TC_K)):
        for k in ks:
            for lam in OURS_LAMBDAS:
                for g in OURS_SPACING:
                    p = BrakeParams(
                        stability_k=k,
                        lambda_c=lam,
                        probe_spacing=g,
                        use_drift=False,
                        reads_think_close=tc,
                    )
                    tag = "det+tc" if tc else "det"
                    configs.append(Config("ours", f"{tag}_K{k}_l{lam}_g{g}", p))
    for tc in (False, True):
        for lam in OURS_WAIT_LAMBDAS:
            p = BrakeParams(
                stability_k=OURS_WAIT_K,
                lambda_c=lam,
                probe_spacing=0,
                use_drift=False,
                reads_think_close=tc,
            )
            tag = "wait+tc" if tc else "wait"
            configs.append(Config("ours", f"{tag}_K{OURS_WAIT_K}_l{lam}", p, select="wait"))
    configs.append(
        Config(
            "ours",
            "K3_l0.995_g128_drift<p25",
            BrakeParams(
                stability_k=3,
                lambda_c=0.995,
                probe_spacing=128,
                drift_m=DRIFT_M,
                drift_delta=thr["drift_p25"],
            ),
            candidate=False,
            note="spec-as-written drift arm (drift stalled), diagnostic only",
        )
    )
    for lam in DEER_LAMBDAS:
        p = BrakeParams(
            stability_k=1,
            lambda_c=lam,
            use_drift=False,
            probe_spacing=0,
            reads_think_close=True,
        )
        configs.append(Config("deer", f"l{lam}", p, select="wait"))
    for pat in DYNASOR_PATIENCE:
        p = BrakeParams(stability_k=pat, lambda_c=0.0, use_drift=False, probe_spacing=0)
        configs.append(Config("dynasor", f"p{pat}", p, select="grid"))
        q = BrakeParams(
            stability_k=pat, lambda_c=0.0, use_drift=False, probe_spacing=0, template_id="dynasor"
        )
        configs.append(
            Config(
                "dynasor",
                f"p{pat}_dynasor-wording",
                q,
                select="grid",
                candidate=False,
                note="dynasor wording, pilot-only sensitivity check",
            )
        )
    for a in EAT_ALPHAS:
        for dl in EAT_DELTAS:
            configs.append(Config("eat", f"a{a}_d{dl:.1e}", EatParams(alpha=a, delta=dl)))
    for m in {c.method for c in configs}:
        n = sum(c.candidate for c in configs if c.method == m)
        if n > MAX_CONFIGS:
            raise ValueError(f"{m}: {n} candidate configurations, at most {MAX_CONFIGS}")
    return configs, thr


# ---------------------------------------------------------------- replay and scoring


def answer_correct(tr: Trace, res: dict[str, Any]) -> bool:
    if res["stop_reason"] == "eos":
        return bool(tr.correct)
    ok = tr.labels.get((res["answer_position"], res["answer_template"]))
    if ok is None:
        raise KeyError(
            f"no label for {res['answer_template']} at {res['answer_position']} "
            f"in {tuple(tr.meta[k] for k in KEY)}"
        )
    return bool(ok)


def run_config(
    traces: Sequence[Trace], cfg: Config | None, max_new_tokens: int
) -> list[dict[str, Any]]:
    """One row per trace. `cfg=None` is plain CoT."""
    rows = []
    for tr in traces:
        if cfg is not None and isinstance(cfg.params, EatParams):
            res = replay_eat(tr.meta, tr.records, cfg.params)
        else:
            res = replay(
                tr.meta,
                tr.records,
                None if cfg is None else cfg.params,
                drift_layer=None,
                max_new_tokens=max_new_tokens,
                select=SELECTORS[cfg.select] if cfg is not None else is_detector,
            )
        rows.append(
            {
                **{k: tr.meta[k] for k in KEY},
                "stop_reason": res["stop_reason"],
                "correct": answer_correct(tr, res),
                "g_reason": res["g_reason"],
                "g_probe": res["g_probe"],
                "g_final": res["g_final"],
                "total_generated": res["total_generated"],
                "probe_prompt_tokens": res["probe_prompt_tokens"],
                "eat_prompt_tokens": res.get("eat_prompt_tokens", 0),
                "total_processed": res["total_generated"]
                + res["probe_prompt_tokens"]
                + res.get("eat_prompt_tokens", 0),
                "n_probes": res["n_probes"],
                "stop_position": res.get("stop_position"),
            }
        )
    return rows


def summarize(rows: Sequence[dict[str, Any]], cot: Sequence[dict[str, Any]], cap: int) -> dict:
    df = pd.DataFrame(rows)
    base = pd.DataFrame(cot)
    early = df.stop_reason.isin(["brake", "eat"]).to_numpy()
    wrong = ~df.correct.to_numpy(bool)
    harm = base.correct.to_numpy(bool) & wrong
    false_brake = early & harm  # spec E: braked wrong while CoT's final answer was right
    return {
        "n": len(df),
        "accuracy": float(df.correct.mean()),
        "mean_total_generated": float(df.total_generated.mean()),
        "reduction_vs_cot": float(1 - df.total_generated.mean() / base.total_generated.mean()),
        "mean_g_reason": float(df.g_reason.mean()),
        "mean_g_probe": float(df.g_probe.mean()),
        "mean_g_final": float(df.g_final.mean()),
        "probe_overhead": float(df.g_probe.sum() / df.total_generated.sum()),
        "mean_probes": float(df.n_probes.mean()),
        "mean_probe_prompt_tokens": float(df.probe_prompt_tokens.mean()),
        "mean_eat_prompt_tokens": float(df.eat_prompt_tokens.mean()),
        "mean_total_processed": float(df.total_processed.mean()),
        "early_stop_rate": float(early.mean()),
        "false_brake_rate": float(false_brake.mean()),  # over all traces (spec E)
        "false_brakes": int(false_brake.sum()),
        "wrong_among_early_stops": float(wrong[early].mean()) if early.any() else None,
        "harm_vs_cot": int(harm.sum()),  # any stop reason
        "stop_reasons": {k: int(v) for k, v in df.stop_reason.value_counts().items()},
        "max_total_generated": int(df.total_generated.max()),
        "within_problem_cap": bool(df.total_generated.max() <= cap),
    }


def choose(results: Sequence[dict[str, Any]], floor: float) -> dict[str, Any]:
    """Per method: the feasible candidate with the fewest mean tokens, else the most accurate."""
    out = {}
    for m in dict.fromkeys(r["method"] for r in results):
        cands = [r for r in results if r["method"] == m and r["candidate"]]
        feas = [r for r in cands if r["accuracy"] >= floor]
        if feas:
            best = min(feas, key=lambda r: (r["mean_total_generated"], -r["accuracy"]))
        else:
            best = max(cands, key=lambda r: (r["accuracy"], -r["mean_total_generated"]))
        out[m] = {"config": best["name"], "feasible": bool(feas), "n_feasible": len(feas)}
    return out


_TRACES: list[Trace] = []


def _run_one(args) -> list[dict[str, Any]]:
    cfg, max_new = args
    return run_config(_TRACES, cfg, max_new)


def _params_dict(p) -> dict[str, Any] | None:
    return None if p is None else asdict(p)


def run_configs(
    traces: list[Trace], configs: Sequence[Config], max_new_tokens: int, workers: int = 1
) -> list[list[dict[str, Any]]]:
    """`run_config` for every configuration, in forked workers where available."""
    global _TRACES
    if workers > 1 and "fork" in mp.get_all_start_methods():
        _TRACES = traces  # inherited by the forked workers
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
            per_cfg = list(ex.map(_run_one, [(c, max_new_tokens) for c in configs]))
        _TRACES = []
        return per_cfg
    return [run_config(traces, c, max_new_tokens) for c in configs]  # no fork: serial


def calibrate(
    traces: list[Trace], max_new_tokens: int, workers: int = 1
) -> tuple[dict[str, Any], pd.DataFrame]:
    cap = 2 * max_new_tokens
    configs, thr = build_configs(traces)
    cot = run_config(traces, None, max_new_tokens)
    per_cfg = run_configs(traces, configs, max_new_tokens, workers)
    cot_summary = summarize(cot, cot, cap)
    floor = cot_summary["accuracy"] - ACC_MARGIN
    results, frames = [], [pd.DataFrame(cot).assign(method="cot", config="cot")]
    for cfg, rows in zip(configs, per_cfg, strict=True):
        results.append(
            {
                "method": cfg.method,
                "name": cfg.name,
                "candidate": cfg.candidate,
                "select": cfg.select,
                "note": cfg.note,
                "params": _params_dict(cfg.params),
                **summarize(rows, cot, cap),
            }
        )
        frames.append(pd.DataFrame(rows).assign(method=cfg.method, config=cfg.name))
    report = {
        "n_traces": len(traces),
        "max_new_tokens": max_new_tokens,
        "problem_cap": cap,
        "cot": cot_summary,
        "accuracy_floor": floor,
        "thresholds": thr,
        "chosen": choose(results, floor),
        "configs": results,
    }
    return report, pd.concat(frames, ignore_index=True)


def _chunks(items: Sequence[Any], n: int) -> list[Sequence[Any]]:
    n = max(1, min(n, len(items)))
    return [items[i::n] for i in range(n)]


def _table(report: dict[str, Any]) -> str:
    cot = report["cot"]
    lines = [
        f"CoT: accuracy {cot['accuracy']:.4f}, mean tokens {cot['mean_total_generated']:.0f}, "
        + f"floor {report['accuracy_floor']:.4f}"
    ]
    for r in report["configs"]:
        flag = "" if r["candidate"] else " (diag)"
        lines.append(
            f"{r['method']:8s} {r['name']:28s} acc {r['accuracy']:.4f} "
            f"tok {r['mean_total_generated']:7.0f} red {r['reduction_vs_cot']:+.3f} "
            f"probe {r['probe_overhead']:.3f} early {r['early_stop_rate']:.2f}{flag}"
        )
    lines.append("chosen: " + json.dumps(report["chosen"]))
    return "\n".join(lines)


def load_traces(
    root: Path, center_path: Path | None, layer: int, annot: str = "annot", workers: int = 4
) -> list[Trace]:
    """Annotated traces of a P-Gen run, with labels, own grades and centered drift
    (no drift without a `center_path`)."""
    center = None
    if center_path is not None:
        with np.load(center_path) as z:
            center, layers = z["center"], [int(x) for x in z["layers"]]
        if layer not in layers:
            raise SystemExit(f"layer {layer} not in the center's layers {layers}")
    paths = annotation_files(root / annot)
    labels = _labels_by_trace(root / "labels/probe_labels.jsonl")
    correct = {
        trace_name(s): s.get("correct")
        for d in sorted(root.glob("shard-*"))
        for s in runinfo.read_jsonl(d / "samples.jsonl")
    }
    jobs = [(c, center, layer, labels, correct) for c in _chunks(paths, workers * 4)]
    traces: list[Trace] = []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(_load_part, jobs):
            traces += part
    traces.sort(key=lambda t: tuple(t.meta[k] for k in KEY))
    print(f"loaded {len(traces)} traces", flush=True)
    return traces


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen-run-id", default="p2-pilot-gen")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--annot", default="annot")
    ap.add_argument("--layer", type=int, default=18, help="centered drift layer (Objective 2)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.gen_run_id)
    root = run_root(cfg, args.tag)
    out = root / "analysis"
    traces = load_traces(root, out / "center.npz", args.layer, args.annot, args.workers)

    report, frame = calibrate(traces, cfg.sampling.max_new_tokens, args.workers)
    report["run_id"] = cfg.run_id
    report["layer"] = args.layer
    runinfo.write_json(out / "calibration.json", report)
    frame.to_parquet(out / "calibration_traces.parquet", index=False)
    print(_table(report))


if __name__ == "__main__":
    main()
