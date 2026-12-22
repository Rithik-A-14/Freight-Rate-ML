from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freight_ml.config import DECEMBER_INPUT_PATH, VALIDATION_PRED_PATH
from freight_ml.ensemble import (
    CANDIDATE_MODELS,
    EXCLUDED_MODELS,
    load_candidate_bundles,
    optimize_simplex_weights,
)
from freight_ml.splits import PREDS_DIR, load_prediction_bundle, save_prediction_bundle


def test_optimize_simplex_weights_synthetic() -> None:
    rng = np.random.default_rng(123)
    n = 500
    true_y = rng.normal(2000.0, 400.0, size=n)
    m1 = true_y + rng.normal(0.0, 50.0, size=n)
    m2 = true_y + rng.normal(0.0, 100.0, size=n)
    m3 = true_y + rng.normal(0.0, 500.0, size=n)
    X = np.column_stack([m1, m2, m3])

    for method in ("slsqp", "dirichlet", "ridge_nonneg"):
        w = optimize_simplex_weights(X, true_y, method=method, seed=42)
        assert w.shape == (3,)
        assert np.all(w >= 0.0)
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert w[0] > w[1] > w[2]


def test_load_candidate_bundles_rejects_excluded_models() -> None:
    for bad in EXCLUDED_MODELS:
        with pytest.raises(ValueError, match="Excluded linear day_of_year models"):
            load_candidate_bundles([bad])


def test_load_candidate_bundles_detects_alignment_mismatch(tmp_path: Path) -> None:
    common = dict(
        holdout_idx=np.array([0, 1]),
        holdout_pred=np.array([100.0, 200.0]),
        val_load_id=np.array(["TE-000001", "TE-000002"]),
        val_pred=np.array([150.0, 250.0]),
        dec_date=np.array(["2025-12-01", "2025-12-02"]),
        dec_pred=np.array([800.0, 810.0]),
    )
    save_prediction_bundle(
        tmp_path / "m_a.npz",
        cv_idx=np.array([0, 1]),
        cv_pred=np.array([100.0, 200.0]),
        model_name="m_a",
        **common,
    )
    save_prediction_bundle(
        tmp_path / "m_b.npz",
        cv_idx=np.array([0, 2]),
        cv_pred=np.array([100.0, 200.0]),
        model_name="m_b",
        **common,
    )
    with pytest.raises(ValueError, match="Alignment mismatch"):
        load_candidate_bundles(["m_a", "m_b"], preds_dir=tmp_path)


def test_saved_ensemble_artifacts_if_present() -> None:
    bundle_path = PREDS_DIR / "ensemble_final.npz"
    summary_path = PREDS_DIR / "ensemble_summary.json"
    if not (bundle_path.is_file() and summary_path.is_file()):
        pytest.skip("Ensemble artifacts not yet generated.")

    bundle = load_prediction_bundle(bundle_path)
    assert len(bundle["val_pred"]) == 12_000
    assert len(bundle["dec_pred"]) == 31
    assert np.all(np.isfinite(bundle["val_pred"])) and np.all(bundle["val_pred"] > 0)
    assert np.all(np.isfinite(bundle["dec_pred"])) and np.all(bundle["dec_pred"] > 0)

    summary = json.loads(summary_path.read_text())
    for bad in EXCLUDED_MODELS:
        assert bad not in summary["candidate_models"]
    assert set(summary["candidate_models"]) == set(CANDIDATE_MODELS)

    weights = summary["final_ensemble"]["weights"]
    assert all(v >= 0.0 for v in weights.values())
    w_sum = sum(weights.values())
    if summary["final_ensemble"]["kind"] == "simplex":
        assert np.isclose(w_sum, 1.0, atol=1e-4)
    else:
        assert 0.95 <= w_sum <= 1.05

    if VALIDATION_PRED_PATH.is_file():
        val_df = pd.read_csv(VALIDATION_PRED_PATH)
        assert list(val_df.columns) == ["load_id", "predicted_rate"]
        assert len(val_df) == 12_000
        assert val_df["load_id"].nunique() == 12_000
        assert np.all(np.isfinite(val_df["predicted_rate"]))
        assert (val_df["predicted_rate"] > 0).all()

    if DECEMBER_INPUT_PATH.is_file():
        dec_df = pd.read_csv(DECEMBER_INPUT_PATH)
        assert list(dec_df.columns) == [
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "date",
            "predicted_rate",
        ]
        assert len(dec_df) == 31
        assert dec_df["pickup"].eq("Lexington").all()
        assert dec_df["delivery"].eq("Fort Wayne").all()
        assert np.isclose(dec_df["distance"], 360.0).all()
        assert dec_df["equipment"].eq("Dry Van").all()
        assert np.isclose(dec_df["weight"], 32_000.0).all()
        assert np.all(np.isfinite(dec_df["predicted_rate"]))
        assert (dec_df["predicted_rate"] > 0).all()
