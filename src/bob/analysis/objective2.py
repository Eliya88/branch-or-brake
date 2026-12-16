"""Objective 2: do hidden-state signals add information beyond token entropy? (spec E, P3)

    python -m bob.analysis.objective2 pilot [--pilot-run p2-pilot-gen]
    python -m bob.analysis.objective2 test --run p2-math500-gen --confirm-frozen

Unit: a detector checkpoint (the positions the controller sees), deer probe template.
Targets from `bob.analysis.features`: Y1 = safe to stop, Y2 = the next answer differs.

Nested logistic models (standardized features, L2, C = 1):

* M0   = position covariates + entropy features (segment entropy stats, EAT, EAT EMA
  mean and variance)
* M1   = M0 + probe features (confidence geo/min, valid flag, stability count k)
* M2   = M1 + drift (value, EMA, slope)
* M0+D = M0 + drift

Every model of one target is fit and scored on exactly the same rows. The first two
detector checkpoints of a trace are dropped for all models: checkpoint 0 has no drift and
checkpoint 1 has no drift slope (it needs two drift values). Position covariates are causal
(tokens so far, segment length, trigger type, checkpoints so far), never relative to the
final length, which is unknown online.

Stage `pilot` (allowed before FREEZE-1, reads only the pilot): 5-fold cross-validation
grouped by problem. The drift layer and form (raw or pilot-centered) are chosen by the
cross-validated AUROC of M0+D on Y1, the input to the primary statistic. Then every model
is refit on the whole pilot at that layer and saved. Reports out-of-fold AUROC/AUPRC with
problem-clustered bootstrap CIs, the paired ΔAUROC(M0+D − M0) (primary) and
ΔAUROC(M2 − M1) (secondary), a likelihood-ratio test (secondary: correlated checkpoints
break its independence assumption) and the standardized drift coefficients, whose sign
says whether high or low drift predicts a safe stop.

Stage `test` scores the frozen pilot models on a test run's logs. It needs
`--confirm-frozen`, because it must run only after FREEZE-1, so no test number can shape
the layer choice or the controller.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from bob.orchestration import runinfo
from bob.orchestration.generate import DEFAULT_TAG, run_root
from bob.orchestration.registry import load_registry_entry

KEY = ["problem_id", "seed", "sample_idx"]
LAYERS = (7, 14, 18, 21, 24, 27)
FORMS = {"raw": "drift_L{}", "centered": "cdrift_L{}"}
EAT_ALPHA = 0.1  # EAT timescale 10 (spec C.8)
DRIFT_ALPHA = 0.3

POSITION = ["log_pos", "log_seg", "n_prev", "trig_transition", "trig_interval"]
ENTROPY = ["ent_mean", "ent_max", "ent_p90", "ent_last", "eat", "eat_ema", "log_eat_var"]
PROBE = ["conf_geo", "conf_min", "valid", "stability"]
DRIFT = ["drift", "drift_ema", "drift_slope"]
MODELS = {
    "M0": POSITION + ENTROPY,
    "M1": POSITION + ENTROPY + PROBE,
    "M2": POSITION + ENTROPY + PROBE + DRIFT,
    "M0+D": POSITION + ENTROPY + DRIFT,
}
TARGETS = ("y1", "y2")


# ---------------------------------------------------------------- features


def _ema(x: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponential moving mean and variance (West's update), seeded with the first value."""
    mean = np.empty_like(x)
    var = np.empty_like(x)
    m, v = x[0], 0.0
    for i, xi in enumerate(x):
        if i:
            d = xi - m
            m = m + alpha * d
            v = (1 - alpha) * (v + alpha * d * d)
        mean[i], var[i] = m, v
    return mean, var


def stability_counts(answers: Sequence[str | None]) -> list[int]:
    """Controller stability over consecutive probes (SignalTracker with a probe at each
    checkpoint): +1 on a repeated valid answer, 1 on a new one, 0 on an invalid probe."""
    out, k, last = [], 0, None
    for a in answers:
        if a is None:
            k, last = 0, None
        else:
            k = k + 1 if a == last else 1
            last = a
        out.append(k)
    return out


def derive(cp: pd.DataFrame, drift_col: str, template: str = "deer") -> pd.DataFrame:
    """Model features and targets from a `checkpoints.parquet` table.

    Sequence features are computed over each trace's detector rows in order, and only
    then is checkpoint 0 dropped, so its values still seed the EMAs.
    """
    d = cp[cp.is_detector].sort_values([*KEY, "position"]).reset_index(drop=True)
    t = template
    valid = d[f"{t}_valid"].astype(bool)
    out = pd.DataFrame(
        {
            **{k: d[k] for k in KEY},
            "position": d.position,
            "log_pos": np.log1p(d.position),
            "log_seg": np.log1p(d.segment_tokens),
            "trig_transition": (d.trigger == "transition").astype(float),
            "trig_interval": (d.trigger == "interval").astype(float),
            "ent_mean": d.ent_mean,
            "ent_max": d.ent_max,
            "ent_p90": d.ent_p90,
            "ent_last": d.ent_last,
            "eat": d.eat,
            "conf_geo": d[f"{t}_conf_geo"].where(valid, 0.0).fillna(0.0),
            "conf_min": d[f"{t}_conf_min"].where(valid, 0.0).fillna(0.0),
            "valid": valid.astype(float),
            "drift": d[drift_col],
            "y1": d[f"y1_{t}"],
            "y2": d[f"y2_{t}"],
        }
    )
    seen = d[f"{t}_normalized"].where(valid, None)
    parts = []
    for _, g in out.groupby(KEY, sort=False):
        g = g.copy()
        g["n_prev"] = np.log1p(np.arange(len(g)))
        m, v = _ema(g.eat.to_numpy(float), EAT_ALPHA)
        g["eat_ema"], g["log_eat_var"] = m, np.log(v + 1e-8)
        g["stability"] = stability_counts(list(seen.loc[g.index]))
        dr = g.drift.to_numpy(float)
        dm = np.full_like(dr, np.nan)
        if len(dr) > 1:
            dm[1:], _ = _ema(dr[1:], DRIFT_ALPHA)
        g["drift_ema"] = dm
        g["drift_slope"] = np.r_[np.nan, np.diff(dr)]
        parts.append(g.iloc[1:])  # checkpoint 0 has no drift
    return pd.concat(parts, ignore_index=True)


def model_rows(f: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows usable by every model for `target`: target known, all M2 features finite.

    This drops checkpoint 1 of each trace as well, whose drift slope is undefined.
    """
    cols = MODELS["M2"]
    ok = f[target].notna() & np.isfinite(f[cols].to_numpy(float)).all(axis=1)
    return f[ok].reset_index(drop=True)


# ---------------------------------------------------------------- metrics


def _ranks(scores: np.ndarray) -> tuple[np.ndarray, int]:
    uniq, inv = np.unique(scores, return_inverse=True)
    return inv, len(uniq)


def weighted_auroc(y: np.ndarray, inv: np.ndarray, n_u: int, w: np.ndarray) -> float:
    """AUROC with row weights, exact with ties. `inv` indexes ascending unique scores."""
    pos = np.bincount(inv, weights=w * y, minlength=n_u)
    neg = np.bincount(inv, weights=w * (1 - y), minlength=n_u)
    p, n = pos.sum(), neg.sum()
    if p == 0 or n == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (p * n))


def weighted_auprc(y: np.ndarray, inv: np.ndarray, n_u: int, w: np.ndarray) -> float:
    """Average precision with row weights, thresholds at unique scores (as sklearn)."""
    pos = np.bincount(inv, weights=w * y, minlength=n_u)[::-1]
    neg = np.bincount(inv, weights=w * (1 - y), minlength=n_u)[::-1]
    p = pos.sum()
    if p == 0:
        return float("nan")
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    return float((pos / p * prec).sum())


def cluster_weights(groups: np.ndarray, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Row weights of a bootstrap that resamples whole problems, one array per resample."""
    codes, uniq = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    n = len(uniq)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[codes].astype(float)


def score_models(
    y: np.ndarray, preds: dict[str, np.ndarray], groups: np.ndarray, n_boot: int, seed: int
) -> dict[str, Any]:
    """AUROC/AUPRC per model with clustered CIs, plus the two paired ΔAUROC statistics."""
    y = y.astype(float)
    ones = np.ones(len(y))
    ranks = {m: _ranks(p) for m, p in preds.items()}
    boot: dict[str, list[float]] = {m: [] for m in preds}
    boot_pr: dict[str, list[float]] = {m: [] for m in preds}
    for w in cluster_weights(groups, n_boot, seed):
        for m in preds:
            boot[m].append(weighted_auroc(y, *ranks[m], w))
            boot_pr[m].append(weighted_auprc(y, *ranks[m], w))
    boot = {m: np.array(v) for m, v in boot.items()}
    boot_pr = {m: np.array(v) for m, v in boot_pr.items()}
    res: dict[str, Any] = {"n_rows": len(y), "n_problems": len(set(groups)), "rate": y.mean()}
    for m in preds:
        res[m] = {
            "auroc": weighted_auroc(y, *ranks[m], ones),
            "auroc_ci": _ci(boot[m]),
            "auprc": weighted_auprc(y, *ranks[m], ones),
            "auprc_ci": _ci(boot_pr[m]),
        }
    for name, (a, b) in {
        "d_primary(M0+D-M0)": ("M0+D", "M0"),
        "d_secondary(M2-M1)": ("M2", "M1"),
    }.items():
        if a in preds and b in preds:
            res[name] = {
                "delta": res[a]["auroc"] - res[b]["auroc"],
                "ci": _ci(boot[a] - boot[b]),
            }
    return res


def _ci(x: np.ndarray) -> list[float]:
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


# ---------------------------------------------------------------- models


def new_model() -> Pipeline:
    # L2 penalty with the default strength (C = 1).
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def oof_predict(rows: pd.DataFrame, target: str, cols: Sequence[str], folds: int) -> np.ndarray:
    """Out-of-fold P(target) with folds grouped by problem."""
    X, y = rows[list(cols)].to_numpy(float), rows[target].to_numpy(int)
    out = np.empty(len(rows))
    for tr, te in GroupKFold(folds).split(X, y, rows.problem_id):
        out[te] = new_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def lr_test(rows: pd.DataFrame, target: str, small: Sequence[str], big: Sequence[str]) -> dict:
    """Likelihood-ratio test of nested unpenalized logits (secondary, see docstring)."""
    import statsmodels.api as sm
    from scipy.stats import chi2

    y = rows[target].to_numpy(int)

    def ll(cols):
        X = rows[list(cols)].to_numpy(float)
        X = StandardScaler().fit_transform(X[:, X.std(axis=0) > 0])  # constant columns
        fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0, method="lbfgs", maxiter=5000)
        return fit.llf, bool(fit.mle_retvals["converged"])

    (ll_big, ok_big), (ll_small, ok_small) = ll(big), ll(small)
    stat = 2 * (ll_big - ll_small)
    df = len(set(big) - set(small))
    return {
        "lr_stat": float(stat),
        "df": df,
        "p": float(chi2.sf(stat, df)),
        "converged": ok_big and ok_small,
    }


def std_coefs(model: Pipeline, cols: Sequence[str]) -> dict[str, float]:
    return dict(zip(cols, map(float, model[-1].coef_[0]), strict=True))


# ---------------------------------------------------------------- stages


def _load_cp(run_id: str, tag: str) -> pd.DataFrame:
    return pd.read_parquet(
        run_root(load_registry_entry(run_id), tag) / "analysis/checkpoints.parquet"
    )


def pilot_stage(cp: pd.DataFrame, folds: int, n_boot: int, seed: int) -> tuple[dict, dict]:
    """Layer choice, out-of-fold scores and the refit models. Returns (report, models)."""
    selection = []
    for form, pattern in FORMS.items():
        for layer in LAYERS:
            col = pattern.format(layer)
            if col not in cp or cp[col].notna().sum() == 0:
                continue
            rows = model_rows(derive(cp, col), "y1")
            p = oof_predict(rows, "y1", MODELS["M0+D"], folds)
            inv, n_u = _ranks(p)
            auc = weighted_auroc(rows.y1.to_numpy(float), inv, n_u, np.ones(len(p)))
            selection.append({"form": form, "layer": layer, "col": col, "cv_auroc_m0d_y1": auc})
    best = max(selection, key=lambda s: s["cv_auroc_m0d_y1"])
    feats = derive(cp, best["col"])
    report: dict[str, Any] = {
        "selection": selection,
        "chosen": {k: best[k] for k in ("form", "layer", "col")},
        "folds": folds,
        "n_boot": n_boot,
        "features": MODELS,
        "targets": {},
    }
    models: dict[str, Any] = {"chosen": report["chosen"], "models": {}}
    for target in TARGETS:
        rows = model_rows(feats, target)
        preds = {m: oof_predict(rows, target, cols, folds) for m, cols in MODELS.items()}
        res = score_models(
            rows[target].to_numpy(float), preds, rows.problem_id.to_numpy(), n_boot, seed
        )
        res["lr_test"] = {
            "M0+D vs M0": lr_test(rows, target, MODELS["M0"], MODELS["M0+D"]),
            "M2 vs M1": lr_test(rows, target, MODELS["M1"], MODELS["M2"]),
        }
        y = rows[target].to_numpy(int)
        fitted = {m: new_model().fit(rows[list(c)].to_numpy(float), y) for m, c in MODELS.items()}
        res["drift_coefs"] = {
            m: {k: v for k, v in std_coefs(fitted[m], MODELS[m]).items() if k in DRIFT}
            for m in ("M0+D", "M2")
        }
        # The three drift features are collinear, so their joint coefficients do not show
        # the direction. The sign of drift alone added to M0 does.
        one = [*MODELS["M0"], "drift"]
        res["drift_coefs"]["M0+drift_only"] = std_coefs(
            new_model().fit(rows[one].to_numpy(float), y), one
        )["drift"]
        res["coefs_M2"] = std_coefs(fitted["M2"], MODELS["M2"])
        report["targets"][target] = res
        models["models"][target] = fitted
    return report, models


def evaluate_frozen(cp: pd.DataFrame, models: dict, n_boot: int, seed: int) -> dict:
    feats = derive(cp, models["chosen"]["col"])
    out: dict[str, Any] = {"chosen": models["chosen"], "targets": {}}
    for target, fitted in models["models"].items():
        rows = model_rows(feats, target)
        preds = {
            m: fitted[m].predict_proba(rows[list(MODELS[m])].to_numpy(float))[:, 1] for m in MODELS
        }
        out["targets"][target] = score_models(
            rows[target].to_numpy(float), preds, rows.problem_id.to_numpy(), n_boot, seed
        )
    return out


def _summary(report: dict) -> str:
    lines = []
    for target, r in report["targets"].items():
        cells = " ".join(f"{m}={r[m]['auroc']:.3f}" for m in MODELS)
        p, s = r["d_primary(M0+D-M0)"], r["d_secondary(M2-M1)"]
        lines.append(
            f"{target} (n={r['n_rows']}, rate={r['rate']:.3f}): {cells} | "
            f"dPrimary={p['delta']:+.4f} {np.round(p['ci'], 4).tolist()} "
            f"dSecondary={s['delta']:+.4f} {np.round(s['ci'], 4).tolist()}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["pilot", "test"])
    ap.add_argument("--pilot-run", default="p2-pilot-gen")
    ap.add_argument("--run", help="test run id (stage test)")
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help="bootstrap resamples (default 2,000 for pilot, 10,000 for test as in spec E)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confirm-frozen", action="store_true", help="required for stage test")
    args = ap.parse_args(argv)

    if args.n_boot is None:
        args.n_boot = 2000 if args.stage == "pilot" else 10000
    pilot_dir = run_root(load_registry_entry(args.pilot_run), args.tag) / "analysis"
    if args.stage == "pilot":
        report, models = pilot_stage(
            _load_cp(args.pilot_run, args.tag), args.folds, args.n_boot, args.seed
        )
        report["git"] = runinfo.git_info()
        runinfo.write_json(pilot_dir / "objective2_pilot.json", report)
        joblib.dump(models, pilot_dir / "objective2_models.joblib")
        print("chosen:", report["chosen"])
        for s in sorted(report["selection"], key=lambda s: -s["cv_auroc_m0d_y1"]):
            print(
                f"  {s['form']:8s} L{s['layer']:<2d} cv AUROC M0+D (y1) {s['cv_auroc_m0d_y1']:.4f}"
            )
        print(_summary(report))
        for t, r in report["targets"].items():
            print(t, "drift coefs:", json.dumps(r["drift_coefs"]))
        return
    if not args.run or not args.confirm_frozen:
        raise SystemExit("stage test needs --run and --confirm-frozen (only after FREEZE-1)")
    models = joblib.load(pilot_dir / "objective2_models.joblib")
    out = evaluate_frozen(_load_cp(args.run, args.tag), models, args.n_boot, args.seed)
    out["git"] = runinfo.git_info()
    dest: Path = run_root(load_registry_entry(args.run), args.tag) / "analysis/objective2_test.json"
    runinfo.write_json(dest, out)
    print(_summary(out))


if __name__ == "__main__":
    main()
