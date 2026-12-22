from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_ml.config import SEED, TARGET_COL
from freight_ml.data import load_raw_data
from freight_ml.models_gbdt import (
    _fit_predict_catboost,
    _fit_predict_histgb,
    _fit_predict_lgb,
    _fit_predict_linear,
    _fit_predict_xgb,
    inverse_transform_target,
    prepare_folds,
    prepare_inference_data,
    transform_target,
)
from freight_ml.splits import (
    PRED_BUNDLE_KEYS,
    PREDS_DIR,
    load_prediction_bundle,
    make_holdout_split,
)


@pytest.mark.parametrize("mode", ["raw", "log1p", "rpm"])
def test_target_transform_round_trip(mode: str) -> None:
    y = np.array([150.0, 1200.5, 4500.0, 12000.0], dtype=np.float64)
    dist = np.array([80.0, 500.0, 1500.0, 2800.0], dtype=np.float64)
    yt = transform_target(y, dist, mode)  # type: ignore[arg-type]
    rec = inverse_transform_target(yt, dist, mode)  # type: ignore[arg-type]
    assert np.allclose(y, rec, rtol=1e-6, atol=1e-6)
    assert np.all(rec >= 1.0)


def test_inverse_transform_clips_positive() -> None:
    dist = np.array([100.0, 500.0], dtype=np.float64)
    assert np.all(inverse_transform_target(np.array([-500.0, -10.0]), dist, "raw") >= 1.0)
    assert np.all(inverse_transform_target(np.array([-5.0, -2.0]), dist, "rpm") >= 1.0)


def test_models_fit_predict_finite_and_unseen_safe() -> None:
    train_df, val_df, dec_df = load_raw_data()
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(train_df), size=2000, replace=False))
    sub = train_df.iloc[idx].reset_index(drop=True)
    y = sub[TARGET_COL].to_numpy(dtype=np.float64)
    fold = make_holdout_split(sub)

    pf = prepare_folds(sub, y, [fold], mode="full", use_quote_signal=False)[0]
    assert np.isfinite(pf.X_tr).all()
    assert np.isfinite(pf.X_va).all()
    assert pf.X_tr.dtype == np.float32

    for kind in ("ridge_spline", "huber_linear"):
        pred = _fit_predict_linear(
            kind,
            pf.X_tr,
            pf.y_tr,
            pf.X_va,
            pf.dist_tr,
            pf.dist_va,
            pf.feature_names,
            target_mode="log1p",
            alpha=5.0,
        )
        assert pred.shape == pf.y_va.shape
        assert np.isfinite(pred).all()
        assert np.all(pred >= 1.0)

    p_hgb = _fit_predict_histgb(
        pf.X_tr,
        pf.y_tr,
        pf.X_va,
        pf.dist_tr,
        pf.dist_va,
        target_mode="rpm",
        loss="l2",
        params={"max_iter": 30},
        seed=SEED,
    )
    p_lgb = _fit_predict_lgb(
        pf.X_tr,
        pf.y_tr,
        pf.X_va,
        pf.dist_tr,
        pf.dist_va,
        target_mode="rpm",
        loss="l2",
        params={"n_estimators": 30},
        y_va=pf.y_va,
        seed=SEED,
    )
    p_xgb = _fit_predict_xgb(
        pf.X_tr,
        pf.y_tr,
        pf.X_va,
        pf.dist_tr,
        pf.dist_va,
        target_mode="rpm",
        loss="l2",
        params={"n_estimators": 30},
        y_va=pf.y_va,
        device="cpu",
        seed=SEED,
    )
    p_cb = _fit_predict_catboost(
        pf.X_tr,
        pf.cat_tr,
        pf.y_tr,
        pf.X_va,
        pf.cat_va,
        pf.dist_tr,
        pf.dist_va,
        pf.feature_names,
        target_mode="rpm",
        loss="l2",
        params={"iterations": 30},
        y_va=pf.y_va,
        seed=SEED,
    )
    for pred in (p_hgb, p_lgb, p_xgb, p_cb):
        assert pred.shape == pf.y_va.shape
        assert np.isfinite(pred).all()
        assert np.all(pred >= 1.0)

    # Check reduced mode on actual december-chart-inputs.csv
    inf_red = prepare_inference_data(
        sub, y, val_df.iloc[:100].reset_index(drop=True), dec_df, mode="reduced"
    )
    assert np.isfinite(inf_red["X_dec"]).all()
    p_dec = _fit_predict_lgb(
        inf_red["X_full"],
        inf_red["y_full"],
        inf_red["X_dec"],
        inf_red["dist_full"],
        inf_red["dist_dec"],
        target_mode="rpm",
        loss="l2",
        params={"n_estimators": 30},
        seed=SEED,
    )
    assert p_dec.shape == (len(dec_df),)
    assert np.isfinite(p_dec).all()
    assert np.all(p_dec >= 1.0)


def test_saved_gbdt_bundles_if_present() -> None:
    summary_path = PREDS_DIR / "gbdt_summary.json"
    if not summary_path.exists():
        pytest.skip("Full GBDT run not executed yet.")
    expected = [
        "gbdt_ridge_spline",
        "gbdt_huber_linear",
        "gbdt_histgb",
        "gbdt_lightgbm",
        "gbdt_xgboost",
        "gbdt_catboost",
        "gbdt_best_reduced",
    ]
    for name in expected:
        p = PREDS_DIR / f"{name}.npz"
        assert p.exists(), f"Missing bundle: {p}"
        b = load_prediction_bundle(p)
        for key in PRED_BUNDLE_KEYS:
            assert key in b
        assert np.isfinite(b["holdout_pred"]).all()
        assert np.isfinite(b["val_pred"]).all()
        assert np.isfinite(b["dec_pred"]).all()
        assert np.all(b["val_pred"] > 0)
        assert np.all(b["dec_pred"] > 0)
        assert len(b["val_pred"]) == 12_000
        assert len(b["dec_pred"]) == 31
        assert len(pd.unique(b["dec_date"])) == 31
