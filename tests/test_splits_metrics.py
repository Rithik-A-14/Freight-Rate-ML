from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freight_ml.baselines import HierarchicalStatBaseline, RidgeBaseline
from freight_ml.config import CV_VAL_MONTHS
from freight_ml.data import load_raw_data
from freight_ml.metrics import mae, mape, r2, regression_metrics, rmse, slice_diagnostics
from freight_ml.splits import (
    assert_no_temporal_leakage,
    get_cv_oof_index,
    load_prediction_bundle,
    make_expanding_cv_splits,
    make_holdout_split,
    save_prediction_bundle,
)


def _sample_df() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    n = len(dates)
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "load_id": np.arange(n),
            "pickup": rng.choice(["A", "B", "C"], size=n),
            "delivery": rng.choice(["D", "E", "F"], size=n),
            "pickup_lat": rng.uniform(30, 42, size=n),
            "pickup_lon": rng.uniform(-100, -75, size=n),
            "delivery_lat": rng.uniform(30, 42, size=n),
            "delivery_lon": rng.uniform(-100, -75, size=n),
            "distance": rng.uniform(200, 1200, size=n),
            "equipment": rng.choice(["Dry Van", "Reefer"], size=n),
            "weight": rng.choice([25000.0, -30000.0, np.nan], size=n),
            "date": dates,
            "market_index": rng.uniform(0.8, 1.2, size=n),
            "quote_signal": rng.uniform(1000, 3000, size=n),
            "posted_rate": rng.uniform(800, 3500, size=n),
        }
    )


def test_holdout_and_cv_splits_no_leakage() -> None:
    df = _sample_df()
    holdout = make_holdout_split(df)
    assert holdout.val_start == "2025-09-01"
    assert holdout.val_end == "2025-10-31"
    assert holdout.train_end == "2025-08-31"

    cv_folds = make_expanding_cv_splits(df)
    assert [f.name for f in cv_folds] == CV_VAL_MONTHS
    assert_no_temporal_leakage(df, [holdout, *cv_folds])

    # Expanding window: each fold's train size strictly grows
    sizes = [len(f.train_idx) for f in cv_folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)

    oof_idx = get_cv_oof_index(cv_folds)
    assert oof_idx.size == sum(len(f.val_idx) for f in cv_folds)


def test_metrics_known_values() -> None:
    yt = np.array([100.0, 200.0, 300.0])
    yp = np.array([110.0, 190.0, 300.0])
    assert rmse(yt, yp) == pytest.approx(np.sqrt(200.0 / 3.0))
    assert mae(yt, yp) == pytest.approx(20.0 / 3.0)
    assert mape(yt, yp) == pytest.approx(((10 / 100) + (10 / 200) + 0) / 3.0 * 100.0)
    assert r2(yt, yp) == pytest.approx(1.0 - (200.0 / 20000.0))

    m = regression_metrics(yt, yp)
    assert set(m.keys()) == {"rmse", "mae", "mape", "r2"}


def test_slice_diagnostics_detects_unseen_lanes() -> None:
    train_df = pd.DataFrame(
        {
            "pickup": ["A", "B"],
            "delivery": ["D", "E"],
            "equipment": ["Dry Van", "Reefer"],
            "distance": [300.0, 900.0],
            "weight": [20000.0, 30000.0],
            "date": pd.to_datetime(["2025-05-01", "2025-05-02"]),
        }
    )
    val_df = pd.DataFrame(
        {
            "pickup": ["A", "UNSEEN"],
            "delivery": ["D", "E"],
            "equipment": ["Dry Van", "Reefer"],
            "distance": [300.0, 900.0],
            "weight": [20000.0, -5000.0],
            "date": pd.to_datetime(["2025-06-01", "2025-06-02"]),
        }
    )
    out = slice_diagnostics(
        val_df, np.array([1000.0, 2000.0]), np.array([1100.0, 1800.0]), train_df=train_df
    )
    assert "overall" in set(out["slice_group"])
    assert "unseen_lane" in set(out["slice_value"])
    assert "has_unseen_city" in set(out["slice_value"])


def test_prediction_bundle_roundtrip(tmp_path: Path) -> None:
    bundle_path = tmp_path / "test_model.npz"
    save_prediction_bundle(
        bundle_path,
        cv_idx=np.array([10, 11]),
        cv_pred=np.array([1000.0, 1200.0]),
        holdout_idx=np.array([20, 21]),
        holdout_pred=np.array([1100.0, 1300.0]),
        val_load_id=np.array(["TE-000001", "TE-000002"], dtype=object),
        val_pred=np.array([1150.0, 1250.0]),
        dec_date=np.array(["2025-12-01", "2025-12-02"]),
        dec_pred=np.array([1400.0, 1450.0]),
        model_name="dummy",
        feature_mode="reduced",
        mlflow_run_id="abc123",
    )
    loaded = load_prediction_bundle(bundle_path)
    assert str(loaded["model_name"]) == "dummy"
    assert np.allclose(loaded["dec_pred"], [1400.0, 1450.0])


def test_baselines_handle_unseen_cities_and_missing_values() -> None:
    df = _sample_df()
    holdout = make_holdout_split(df)
    tr = df.iloc[holdout.train_idx]
    va = df.iloc[holdout.val_idx].copy()
    va.iloc[0, va.columns.get_loc("pickup")] = "NEVER_SEEN_CITY"
    va.iloc[1, va.columns.get_loc("market_index")] = np.nan

    for model in (
        HierarchicalStatBaseline(agg="median", use_rpm=False),
        HierarchicalStatBaseline(agg="mean", use_rpm=False),
        HierarchicalStatBaseline(agg="median", use_rpm=True),
        RidgeBaseline(mode="reduced"),
        RidgeBaseline(mode="full"),
    ):
        model.fit(tr, tr["posted_rate"].to_numpy())
        preds = model.predict(va)
        assert preds.shape == (len(va),)
        assert np.all(np.isfinite(preds))
        assert np.all(preds > 0)


def test_real_data_splits_match_assessment_horizon() -> None:
    train, _, _ = load_raw_data()
    holdout = make_holdout_split(train)
    cv_folds = make_expanding_cv_splits(train)
    assert_no_temporal_leakage(train, [holdout, *cv_folds])
    assert len(holdout.train_idx) + len(holdout.val_idx) == len(train)
