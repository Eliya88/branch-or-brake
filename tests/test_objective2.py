"""Objective 2: weighted metrics, sequence features, nested models on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from bob.analysis.objective2 import (
    MODELS,
    _ranks,
    cluster_weights,
    derive,
    evaluate_frozen,
    model_rows,
    pilot_stage,
    stability_counts,
    weighted_auprc,
    weighted_auroc,
)


def test_weighted_metrics_match_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500).astype(float)
    s = np.round(rng.normal(size=500) + y, 1)  # many ties
    w = rng.integers(0, 4, 500).astype(float)
    inv, n_u = _ranks(s)
    assert weighted_auroc(y, inv, n_u, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w))
    assert weighted_auprc(y, inv, n_u, w) == pytest.approx(
        average_precision_score(y, s, sample_weight=w)
    )


def test_cluster_weights_resample_whole_problems():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    for w in cluster_weights(groups, 20, 0):
        assert w[0] == w[1] and w[3] == w[4] == w[5]
        assert w[[0, 2, 3]].sum() == 3  # three problems drawn


def test_stability_counts_follow_the_controller_rule():
    assert stability_counts(["1", "1", None, "2", "2", "3"]) == [1, 2, 0, 1, 2, 1]


def _table(n_traces=60, n_cp=12, seed=0):
    """Synthetic checkpoints table where drift and confidence carry signal about y1."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_traces):
        solved_at = rng.integers(2, n_cp + 3)
        for i in range(n_cp):
            y1 = float(i >= solved_at)
            valid = rng.random() > 0.05
            rows.append(
                {
                    "problem_id": f"p{t // 2}",
                    "seed": 0,
                    "sample_idx": t % 2,
                    "position": 50 * (i + 1),
                    "is_detector": True,
                    "trigger": "paragraph" if i % 3 else "transition",
                    "segment_tokens": 50,
                    "ent_mean": rng.normal(0.4, 0.1),
                    "ent_max": rng.normal(2.0, 0.3),
                    "ent_p90": rng.normal(1.0, 0.2),
                    "ent_last": rng.normal(0.3, 0.1),
                    "eat": abs(rng.normal(0.5 - 0.3 * y1, 0.2)),
                    "drift_L14": np.nan if i == 0 else rng.normal(0.3 + 0.2 * y1, 0.1),
                    "cdrift_L14": np.nan if i == 0 else rng.normal(0.4 + 0.3 * y1, 0.1),
                    "deer_valid": valid,
                    "deer_normalized": ("ans" if y1 else str(rng.integers(5))) if valid else None,
                    "deer_conf_geo": rng.uniform(0.5 + 0.4 * y1, 1.0) if valid else np.nan,
                    "deer_conf_min": rng.uniform(0.2, 1.0) if valid else np.nan,
                    "y1_deer": y1,
                    "y2_deer": float(rng.random() < 0.2) if i < n_cp - 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def test_derive_drops_checkpoint_zero_and_keeps_rows_aligned():
    cp = _table(n_traces=4, n_cp=5)
    f = derive(cp, "cdrift_L14")
    assert len(f) == 4 * 4
    assert f.drift.notna().all()
    rows = model_rows(f, "y1")
    assert len(rows) == 4 * 3  # checkpoint 1 has no drift slope
    assert set(MODELS["M2"]) <= set(rows.columns)
    assert np.isfinite(rows[MODELS["M2"]].to_numpy(float)).all()


def test_pilot_stage_runs_and_picks_an_informative_drift():
    cp = _table()
    cp = cp.assign(**{f"drift_L{l}": np.nan for l in (7, 18, 21, 24, 27)})
    report, models = pilot_stage(cp, folds=3, n_boot=50, seed=0)
    assert report["chosen"]["col"] in {"drift_L14", "cdrift_L14"}
    r = report["targets"]["y1"]
    assert r["M2"]["auroc"] > 0.7
    assert r["drift_coefs"]["M0+D"]["drift"] > 0  # drift is higher when y1 = 1 here
    lo, hi = r["d_primary(M0+D-M0)"]["ci"]
    assert lo <= r["d_primary(M0+D-M0)"]["delta"] <= hi
    out = evaluate_frozen(_table(seed=1), models, n_boot=20, seed=0)
    assert out["targets"]["y1"]["M2"]["auroc"] > 0.7
