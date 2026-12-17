"""Row 6a configuration grid from the pilot logs, label-free (spec P3, B.4, D row 6a).

    python -m bob.analysis.branch_grid --gen-run-id p2-pilot-gen [--workers 8]

The branch-side thresholds cannot be scored from logs (branches create new tokens), so row
6a runs at most 4 configurations of Branch-or-Brake and 4 of the EAGer-style baseline
online. This module places those configurations from the pilot's level 4-5 annotation logs
without reading any label:

* Each trace is replayed with the FREEZE-1 brake (`BRAKE_PICK`). At every detector
  checkpoint that runs a fresh probe before the brake fires, it records the segment entropy
  statistic (mean token entropy since the previous detector checkpoint, as the online loop
  computes it), the stability count and the probe confidence.
* tau_H candidates are quantiles of the segment entropy over the probed checkpoints where
  the uncertainty arm of the branch rule holds (k < K or confidence < lambda_low).
* The firing rate of a tau_H is the mean number of such checkpoints per trace with
  entropy >= tau_H (tree caps, cooldown and R_min ignored). The EAGer-style theta for that
  rate is the token entropy that the same number of tokens per trace reach, so both methods
  get the same branching opportunity (the spec's label-free rule for row 6a).
* The prune threshold s is the 10th percentile of the per-trace lowest group confidence
  (window 512), so about one CoT trace in ten would be pruned. This mirrors DeepConf's
  conservative setting, which keeps the top 90% of warm-up traces by that score.

Configurations, one factor at a time around a centre (Branch-or-Brake defaults otherwise):
tau_H at q75 with lambda_low 0.9 (centre), tau_H at q50, lambda_low 0.99, and the centre
with pruning. lambda_low = 0.99 only differs from 0.9 at checkpoints with k >= K and a
confidence in [0.9, 0.99), so if it raises the q75 firing rate by less than 15% it is
replaced by tau_H at q90 (rule fixed before seeing the numbers). EAGer-style with M = 4:
theta matched to tau_H at q50, q75 and q90, plus the EAGer paper's initial theta of 2.0.

Every BoB configuration uses a root cooldown (see ROOT_COOLDOWN), so firing rates count
probes from the cooldown-th on.

Pass 2 (Dec 17, decided after the pass-1 report on the same 40 pilot problems, no test data).
Pass 1 (the 4 + 4 configurations above, job 25617247) found that only the pruned BoB
configuration clears the accuracy floor (the unpruned ones lose correct answers in the vote:
oracle 0.875-0.95, accuracy 0.825-0.85), and that tau_H at q75 spends more tokens than CoT
(6,336 against 4,990 for the pruned one, 2.85 branches per problem). lambda_low 0.99 was
kept by the redundancy rule, so tau_H at q90 never ran. Pass 2 adds two sparser pruned
configurations, appended after pass 1 so pass-1 array tasks keep their indices:
tau_H at q90 with pruning, and the same with max_total_branches 3 (at most one fork, a
3-way tree). Pass-2 entries carry `"pass": 2`. Pass-1 entries carry no `pass` key.

Diagnostics (not used for the grid): the same firing statistics on the level 1-3 pilot
traces, which row 6a does not run but MATH-500 does. The first probed checkpoint always has
k <= 1 < K, so the uncertainty arm holds there and an easy problem forks whenever its early
segment entropy reaches tau_H. Per level band and tau_H: firing rate per trace, fraction of
traces with at least one firing, fraction firing at the first probe, and the same counts
without the first `cooldown` probes (what a root cooldown would remove).

Output: `<run>/main/analysis/branch_grid.json`, read by `bob.orchestration.branch_sweep`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from bob.analysis.features import KEY, annotation_files
from bob.branching.stats import lowest_group_conf, segment_stat
from bob.controller.baselines import EagerParams
from bob.controller.policy import (
    Action,
    BrakeParams,
    BranchParams,
    BudgetState,
    SignalTracker,
    decide,
    probe_cost,
    probe_view,
)
from bob.orchestration import runinfo
from bob.orchestration.annotate_run import trace_name
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry
from bob.replay.replay import is_detector
from bob.signals.probe_result import ProbeResult

# FREEZE-1 brake (P3 pass 3, user choice Dec 16): det+tc_K2_l0.998_g128.
BRAKE_PICK = BrakeParams(
    stability_k=2,
    lambda_c=0.998,
    probe_spacing=128,
    use_drift=False,
    reads_think_close=True,
)
# FREEZE-1 branch side (row 6a pass 2, user choice Dec 17): bob_tq90_l0.9_prune_cap3, the
# rule's pick over both passes (report job 25619378: accuracy 0.875, 3,147 tokens on the 40
# pilot L4-5 problems against CoT 0.869 and 4,990). Values copied from the pilot's
# branch_grid.json (a386cfc). The EAGer-style baseline is the rule's pick, eager_rq90.
BRANCH_PICK = BranchParams(
    tau_h=0.7041933438934752,
    lambda_low=0.9,
    max_total_branches=3,
    root_cooldown=True,
    prune_s=9.162273694155738,
)
EAGER_PICK = EagerParams(theta=3.3205885887145996, max_sequences=4)
# FREEZE-1 AIME rule (user choice Dec 17): the per-branch cap stays 32,768 (problem cap
# 65,536), and only 2 rows of a problem fit the 72k cached-token cap. Both methods get
# 2 sequences decoding at once and 3 in total. Branch-or-Brake: b_max 2 (each fork adds one
# child). EAGer-style: max_concurrent 2, max_sequences 3, and unweighted ties broken by the
# summed group confidence of the supporters (with 2 or 3 ballots a lowest-id tie-break
# would hand most ties to the root). MATH-500 uses BRANCH_PICK and EAGER_PICK unchanged.
BRANCH_PICK_AIME = replace(BRANCH_PICK, b_max=2)
EAGER_PICK_AIME = replace(EAGER_PICK, max_sequences=3, max_concurrent=2, tie_break="group_conf")
LEVELS = (4, 5)
TAU_QUANTILES = (0.5, 0.75, 0.9)
LAMBDA_LOW = 0.9
LAMBDA_LOW_ALT = 0.99
# Root cooldown (decided Dec 16 from the diagnostics of a33a299): on L1-3, 13% of traces
# fire at the first probe at q75 and 61% at q50, while the cooldown removes few L4-5 firings
# (q75: 56% -> 50% of traces fire). tau_H is still taken over every uncertain probed
# checkpoint (the numbers the decision was made on). Firing rates for the lambda_low check
# and the EAGer rate matching count only probes the cooldown allows.
ROOT_COOLDOWN = True
LAMBDA_REDUNDANT = 0.15  # lambda_low 0.99 must raise the firing rate by this much to stay
PRUNE_PERCENTILE = 10
EAGER_PAPER_THETA = 2.0
# M is reduced from EAGer's 32 to fit a 24 GB card: a single problem is never evicted, so
# M rows of prompt + 16,384 tokens must fit under the sweep's cached-token cap.
EAGER_M = 4
MAX_CONFIGS = 4  # per method, pass 1
PASS2_TOTAL_CAP = 3  # max_total_branches of the capped pass-2 configuration
MAX_PASS2_CONFIGS = 2


def uncertain(stability: int, conf: float | None, k: int, lambda_low: float) -> bool:
    """The uncertainty arm of the branch rule (B.4), as `policy._branch` tests it."""
    return stability < k or conf is None or conf < lambda_low


def probed_checkpoints(
    records: Sequence[dict[str, Any]],
    entropy: np.ndarray,
    brake: BrakeParams,
    stat: str = "mean",
    max_new_tokens: int = 16_384,
) -> list[dict[str, Any]]:
    """Replay `brake` over a trace's detector checkpoints and return, for each freshly
    probed checkpoint the brake did not stop at, its segment entropy, stability and
    probe confidence. Stops at the brake."""
    tracker = SignalTracker(brake)
    cap = 2 * max_new_tokens
    out = []
    prev = 0
    g_probe = 0
    n_probes = 0
    for rec in records:
        if not is_detector(rec):
            continue
        pos = rec["position"]
        h = segment_stat(entropy[prev:pos], stat)
        prev = pos
        view = None
        if tracker.should_probe(pos):
            pr = ProbeResult(**rec["probes"][brake.template_id])
            g_probe += probe_cost(pr, brake)
            n_probes += 1
            view = probe_view(pr)
        state = tracker.update(pos, rec["detected_at"], None, view, seg_entropy=h)
        d = decide(state, BudgetState(rec["detected_at"] + g_probe, cap), brake)
        if d.action is Action.BRAKE:
            break
        if view is not None:
            out.append(
                {
                    "position": pos,
                    "h": h,
                    "stability": state.stability,
                    "conf": view.conf,
                    "probe_idx": n_probes,
                }
            )
    return out


def theta_for_rate(token_entropy: np.ndarray, n_traces: int, rate: float) -> float:
    """The token entropy that `rate` tokens per trace reach or exceed, over the pooled
    tokens of `n_traces` traces (the rate-th largest value per trace)."""
    k = round(rate * n_traces)
    if k <= 0:
        return float(np.nextafter(token_entropy.max(), np.inf))
    k = min(k, token_entropy.size)
    return float(np.partition(token_entropy, -k)[-k])


def fires(p: dict[str, Any], tau: float, lam: float, min_probe_idx: int = 1) -> bool:
    """The entropy and uncertainty gates of the branch rule hold at this probed checkpoint
    (tree caps, cooldown and R_min ignored)."""
    return (
        p.get("probe_idx", 1) >= min_probe_idx
        and not math.isnan(p["h"])
        and p["h"] >= tau
        and uncertain(p["stability"], p["conf"], BRAKE_PICK.stability_k, lam)
    )


def fire_rate(
    points: Sequence[dict[str, Any]], n_traces: int, tau: float, lam: float, min_probe_idx: int = 1
) -> float:
    return sum(fires(p, tau, lam, min_probe_idx) for p in points) / n_traces


def band_diagnostics(
    traces: Sequence[Sequence[dict[str, Any]]], tau: dict[str, float], lam: float = LAMBDA_LOW
) -> dict[str, Any]:
    """Firing statistics of each tau over traces, each given as its list of points."""
    n = len(traces)
    # A child may fork at its cooldown-th probe (B.4), so a root cooldown would allow this one.
    skip = BranchParams().cooldown
    out: dict[str, Any] = {"n_traces": n}
    for name, t in tau.items():
        first = [next((p for p in pts if fires(p, t, lam)), None) for pts in traces]
        fired = [f for f in first if f is not None]
        out[name] = {
            "fire_rate_per_trace": sum(fires(p, t, lam) for pts in traces for p in pts) / n,
            "frac_traces_fired": len(fired) / n,
            "frac_fired_at_first_probe": sum(f["probe_idx"] == 1 for f in fired) / n,
            "median_first_fire_position": float(np.median([f["position"] for f in fired]))
            if fired
            else None,
            "root_cooldown_fire_rate_per_trace": sum(
                fires(p, t, lam, skip) for pts in traces for p in pts
            )
            / n,
            "root_cooldown_frac_traces_fired": sum(
                any(fires(p, t, lam, skip) for p in pts) for pts in traces
            )
            / n,
        }
    return out


def build_grid(
    points: Sequence[dict[str, Any]],
    token_entropy: np.ndarray,
    lowest_gc: Sequence[float],
    n_traces: int,
) -> dict[str, Any]:
    k = BRAKE_PICK.stability_k
    hs = np.array(
        [
            p["h"]
            for p in points
            if not math.isnan(p["h"]) and uncertain(p["stability"], p["conf"], k, LAMBDA_LOW)
        ]
    )
    tau = {f"q{round(q * 100)}": float(np.quantile(hs, q)) for q in TAU_QUANTILES}
    first = BranchParams().cooldown if ROOT_COOLDOWN else 1  # first probe that may fork
    rate = {name: fire_rate(points, n_traces, t, LAMBDA_LOW, first) for name, t in tau.items()}
    theta = {name: theta_for_rate(token_entropy, n_traces, r) for name, r in rate.items()}
    prune_s = float(np.nanpercentile(np.asarray(lowest_gc, dtype=np.float64), PRUNE_PERCENTILE))
    paper_rate = float((token_entropy >= EAGER_PAPER_THETA).sum() / n_traces)

    rate_alt = fire_rate(points, n_traces, tau["q75"], LAMBDA_LOW_ALT, first)
    replace_alt = rate_alt < rate["q75"] * (1 + LAMBDA_REDUNDANT)
    if replace_alt:
        third = (
            "bob_tq90_l0.9",
            BranchParams(tau_h=tau["q90"], lambda_low=LAMBDA_LOW, root_cooldown=ROOT_COOLDOWN),
        )
    else:
        third = (
            "bob_tq75_l0.99",
            BranchParams(tau_h=tau["q75"], lambda_low=LAMBDA_LOW_ALT, root_cooldown=ROOT_COOLDOWN),
        )
    centre = BranchParams(tau_h=tau["q75"], lambda_low=LAMBDA_LOW, root_cooldown=ROOT_COOLDOWN)
    bob = [
        ("bob_tq75_l0.9", centre),
        (
            "bob_tq50_l0.9",
            BranchParams(tau_h=tau["q50"], lambda_low=LAMBDA_LOW, root_cooldown=ROOT_COOLDOWN),
        ),
        third,
        (
            "bob_tq75_l0.9_prune",
            BranchParams(
                tau_h=tau["q75"],
                lambda_low=LAMBDA_LOW,
                prune_s=prune_s,
                root_cooldown=ROOT_COOLDOWN,
            ),
        ),
    ]
    eager = [
        (f"eager_r{name}", EagerParams(theta=theta[name], max_sequences=EAGER_M))
        for name in ("q50", "q75", "q90")
    ]
    eager.append(
        (f"eager_th{EAGER_PAPER_THETA}", EagerParams(EAGER_PAPER_THETA, max_sequences=EAGER_M))
    )
    sparse = {
        "tau_h": tau["q90"],
        "lambda_low": LAMBDA_LOW,
        "prune_s": prune_s,
        "root_cooldown": ROOT_COOLDOWN,
    }
    pass2 = [
        ("bob_tq90_l0.9_prune", BranchParams(**sparse)),
        (
            f"bob_tq90_l0.9_prune_cap{PASS2_TOTAL_CAP}",
            BranchParams(**sparse, max_total_branches=PASS2_TOTAL_CAP),
        ),
    ]
    if len(bob) > MAX_CONFIGS or len(eager) > MAX_CONFIGS:
        raise ValueError(f"row 6a allows at most {MAX_CONFIGS} configurations per method")
    if len(pass2) > MAX_PASS2_CONFIGS:
        raise ValueError(f"pass 2 allows at most {MAX_PASS2_CONFIGS} configurations")
    for _, b in bob + pass2:
        if b.lambda_low > BRAKE_PICK.lambda_c:
            raise ValueError("need lambda_low <= lambda_c")
    configs = [{"name": n, "method": "bob", "branch": asdict(b), "eager": None} for n, b in bob]
    configs += [
        {"name": n, "method": "eager", "branch": None, "eager": asdict(e)} for n, e in eager
    ]
    configs += [
        {"name": n, "method": "bob", "branch": asdict(b), "eager": None, "pass": 2}
        for n, b in pass2
    ]
    return {
        "brake": asdict(BRAKE_PICK),
        "levels": list(LEVELS),
        "n_traces": n_traces,
        "n_probed_checkpoints": len(points),
        "n_uncertain_checkpoints": int(hs.size),
        "tau_h": tau,
        "fire_rate_per_trace": rate,
        "root_cooldown": ROOT_COOLDOWN,
        "lambda_low_check": {
            "fire_rate_q75_l0.9": rate["q75"],
            "fire_rate_q75_l0.99": rate_alt,
            "relative_increase": rate_alt / rate["q75"] - 1 if rate["q75"] else None,
            "threshold": LAMBDA_REDUNDANT,
            "replaced_by_tq90": bool(replace_alt),
        },
        "eager_theta": theta,
        "eager_paper_theta_rate_per_trace": paper_rate,
        "prune_s": prune_s,
        "prune_percentile": PRUNE_PERCENTILE,
        "token_entropy_quantiles": {
            str(q): float(np.quantile(token_entropy, q)) for q in (0.5, 0.9, 0.99, 0.999)
        },
        "configs": configs,
    }


def load_config(entry: dict[str, Any]) -> tuple[BranchParams | None, EagerParams | None]:
    """The parameters of one grid configuration."""
    b = BranchParams(**entry["branch"]) if entry.get("branch") else None
    e = EagerParams(**entry["eager"]) if entry.get("eager") else None
    return b, e


def _trace_part(args) -> list[dict[str, Any]]:
    paths, max_new, levels = args
    out = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as z:
            ent, conf = z["entropy"].astype(np.float64), z["conf"].astype(np.float64)
        out.append(
            {
                "key": tuple(data["meta"][k] for k in KEY),
                "level": levels[path.stem],
                "points": probed_checkpoints(
                    data["checkpoints"], ent, BRAKE_PICK, max_new_tokens=max_new
                ),
                "lowest_gc": lowest_group_conf(conf, BranchParams().prune_window),
                "entropy": ent.astype(np.float32),
            }
        )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen-run-id", default="p2-pilot-gen")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--annot", default="annot")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = load_registry_entry(args.gen_run_id)
    root = run_root(cfg, args.tag)
    level = {
        trace_name(s): s.get("level")
        for d in sorted(root.glob("shard-*"))
        for s in runinfo.read_jsonl(d / "samples.jsonl")
    }
    paths = [p for p in annotation_files(root / args.annot) if level.get(p.stem) is not None]
    if not paths:
        raise SystemExit("no annotation files with a level found")
    chunks = [paths[i :: args.workers * 4] for i in range(min(len(paths), args.workers * 4))]
    lv = {p.stem: level[p.stem] for p in paths}
    every: list[dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers) as ex:
        for part in ex.map(_trace_part, [(c, cfg.sampling.max_new_tokens, lv) for c in chunks]):
            every += part
    every.sort(key=lambda t: t["key"])
    traces = [t for t in every if t["level"] in LEVELS]
    if not traces:
        raise SystemExit("no level 4-5 traces found")
    points = [p for t in traces for p in t["points"]]
    pooled = np.concatenate([t["entropy"] for t in traces]).astype(np.float64)
    grid = build_grid(points, pooled, [t["lowest_gc"] for t in traces], len(traces))
    grid["diagnostics"] = {
        "levels_1_3": band_diagnostics(
            [t["points"] for t in every if t["level"] in (1, 2, 3)], grid["tau_h"]
        ),
        "levels_4_5": band_diagnostics([t["points"] for t in traces], grid["tau_h"]),
    }
    grid["source"] = {"gen_run_id": cfg.run_id, "tag": args.tag, "annot": args.annot}
    grid["git"] = runinfo.git_info()
    out = root / "analysis" / "branch_grid.json"
    runinfo.write_json(out, grid)
    print(json.dumps({k: v for k, v in grid.items() if k not in ("configs", "git")}, indent=1))
    for c in grid["configs"]:
        print(c["name"], json.dumps(c["branch"] or c["eager"]))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
