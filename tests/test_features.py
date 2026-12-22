from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freight_ml.config import TARGET_COL
from freight_ml.data import load_raw_data
from freight_ml.features import FeaturePipeline


@pytest.fixture(scope="module")
def raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return load_raw_data()


@pytest.fixture(scope="module")
def small_train(raw_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]) -> pd.DataFrame:
    train, _, _ = raw_data
    return train.iloc[:6000].copy()


def test_full_mode_no_nans_infs_and_shapes(
    raw_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, val, _ = raw_data
    pipe = FeaturePipeline(mode="full")
    X_tr = pipe.fit_transform(train, train[TARGET_COL], use_oof_te=True)
    X_va = pipe.transform(val)

    assert X_tr.shape[0] == len(train)
    assert X_va.shape[0] == len(val)
    assert list(X_tr.columns) == list(X_va.columns)
    assert list(X_tr.columns) == pipe.get_feature_names_out()
    assert X_tr.index.equals(train.index)
    assert X_va.index.equals(val.index)

    assert np.isfinite(X_tr.to_numpy()).all()
    assert np.isfinite(X_va.to_numpy()).all()
    assert X_tr.isna().sum().sum() == 0
    assert X_va.isna().sum().sum() == 0

    for col in (
        "haversine_miles",
        "bearing_sin",
        "bearing_cos",
        "detour_ratio",
        "midpoint_lat",
        "midpoint_lon",
        "pickup_dist_to_nearest_hub",
        "pickup_cluster_id",
        "te_equip_rpm",
        "te_pickup_rpm",
        "te_delivery_rpm",
        "te_lane_rpm",
        "knn_lane_rpm",
        "thanksgiving_proximity",
        "christmas_proximity",
        "market_index",
        "weight_was_negative",
    ):
        assert col in X_tr.columns


def test_quote_signal_default_off_and_opt_in(small_train: pd.DataFrame) -> None:
    pipe_default = FeaturePipeline(mode="full")
    X_default = pipe_default.fit_transform(small_train, small_train[TARGET_COL], use_oof_te=False)
    assert not any("quote_signal" in c for c in X_default.columns)

    pipe_qs = FeaturePipeline(mode="full", use_quote_signal=True)
    X_qs = pipe_qs.fit_transform(small_train, small_train[TARGET_COL], use_oof_te=False)
    assert "quote_signal" in X_qs.columns
    assert "quote_signal_x_distance" in X_qs.columns
    assert "quote_signal_missing" in X_qs.columns


def test_reduced_mode_december_inputs(
    raw_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, val, dec = raw_data
    pipe = FeaturePipeline(mode="reduced")
    X_tr = pipe.fit_transform(train, train[TARGET_COL], use_oof_te=True)
    X_va = pipe.transform(val)
    X_dec = pipe.transform(dec)

    assert X_dec.shape == (len(dec), X_tr.shape[1])
    assert list(X_dec.columns) == list(X_tr.columns)
    assert list(X_dec.columns) == list(X_va.columns)
    assert not any("market_index" in c for c in X_dec.columns)
    assert not any("quote_signal" in c for c in X_dec.columns)
    assert np.isfinite(X_dec.to_numpy()).all()
    assert X_dec.isna().sum().sum() == 0

    # Christmas week flags should activate for 2025-12-25
    xmas_idx = dec.index[dec["date"] == pd.Timestamp("2025-12-25")]
    assert len(xmas_idx) == 1
    assert X_dec.loc[xmas_idx[0], "is_holiday"] == 1.0
    assert X_dec.loc[xmas_idx[0], "is_christmas_week"] == 1.0
    assert X_dec.loc[xmas_idx[0], "christmas_proximity"] == pytest.approx(1.0)


def test_unseen_cities_generalize_cleanly(
    raw_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, val, _ = raw_data
    pipe = FeaturePipeline(mode="full")
    pipe.fit(train, train[TARGET_COL])

    train_lanes = set((train["pickup"] + "->" + train["delivery"]).unique())
    unseen_mask = ~(val["pickup"] + "->" + val["delivery"]).isin(train_lanes)
    unseen_val = val.loc[unseen_mask].copy()
    assert len(unseen_val) == 1461

    X_unseen = pipe.transform(unseen_val)
    assert np.isfinite(X_unseen.to_numpy()).all()
    assert (X_unseen["is_unseen_lane"] == 1.0).all()
    assert ((X_unseen["knn_lane_rpm"] > 0.5) & (X_unseen["knn_lane_rpm"] < 10.0)).all()
    cp_rpm = X_unseen["te_cluster_pair_rpm"]
    assert ((cp_rpm > 0.5) & (cp_rpm < 10.0)).all()


def test_zero_leakage_shuffle_and_perturbation_invariance(
    raw_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, val, _ = raw_data
    pipe = FeaturePipeline(mode="full")
    pipe.fit(train.iloc[:8000], train[TARGET_COL].iloc[:8000])

    sample = val.iloc[:500].copy()
    X_orig = pipe.transform(sample)

    # Shuffle rows and verify exact alignment
    shuffled = sample.sample(frac=1.0, random_state=7)
    X_shuf = pipe.transform(shuffled).loc[sample.index]
    pd.testing.assert_frame_equal(X_orig, X_shuf, check_exact=False, rtol=1e-12, atol=1e-12)

    # Mutate rows 100..500 wildly; rows 0..100 must be identical
    perturbed = sample.copy()
    perturbed.iloc[100:, perturbed.columns.get_loc("market_index")] = 999.0
    perturbed.iloc[100:, perturbed.columns.get_loc("weight")] = -999_999.0
    perturbed.iloc[100:, perturbed.columns.get_loc("distance")] = 50_000.0
    X_pert = pipe.transform(perturbed)
    pd.testing.assert_frame_equal(
        X_orig.iloc[:100], X_pert.iloc[:100], check_exact=False, rtol=1e-12, atol=1e-12
    )


def test_fit_transform_oof_differs_from_insample(small_train: pd.DataFrame) -> None:
    pipe_oof = FeaturePipeline(mode="full", oof_splits=5, seed=42)
    X_oof = pipe_oof.fit_transform(small_train, small_train[TARGET_COL], use_oof_te=True)
    X_ins = pipe_oof.transform(small_train)

    # OOF target encoding must differ from in-sample encoding
    assert not np.allclose(
        X_oof["te_lane_equip_rpm"].to_numpy(),
        X_ins["te_lane_equip_rpm"].to_numpy(),
    )
    # Non-target features must be identical
    assert np.allclose(
        X_oof["haversine_miles"].to_numpy(),
        X_ins["haversine_miles"].to_numpy(),
    )


def test_negative_weight_treatments(small_train: pd.DataFrame) -> None:
    neg_rows = small_train.loc[small_train["weight"] < 0].copy()
    assert len(neg_rows) > 0

    pipe_abs = FeaturePipeline(mode="full", weight_treatment="abs")
    pipe_abs.fit(small_train, small_train[TARGET_COL])
    X_abs = pipe_abs.transform(neg_rows)
    assert (X_abs["weight_was_negative"] == 1.0).all()
    assert (X_abs["weight_clean"] > 0).all()
    expected_abs = np.clip(np.abs(neg_rows["weight"].to_numpy()), 1_000.0, 80_000.0)
    assert np.allclose(X_abs["weight_clean"].to_numpy(), expected_abs)

    pipe_imp = FeaturePipeline(mode="full", weight_treatment="impute")
    pipe_imp.fit(small_train, small_train[TARGET_COL])
    X_imp = pipe_imp.transform(neg_rows)
    assert (X_imp["weight_was_negative"] == 1.0).all()
    assert np.allclose(X_imp["weight_clean"].to_numpy(), pipe_imp.weight_median_)


def test_holiday_and_detour_features(
    raw_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    train, val, _ = raw_data
    pipe = FeaturePipeline(mode="full")
    pipe.fit(train, train[TARGET_COL])

    X_val = pipe.transform(val)
    tg_mask = val["date"] == pd.Timestamp("2025-11-27")
    if tg_mask.any():
        assert (X_val.loc[tg_mask, "is_holiday"] == 1.0).all()
        assert (X_val.loc[tg_mask, "is_thanksgiving_week"] == 1.0).all()
        assert np.allclose(X_val.loc[tg_mask, "thanksgiving_proximity"], 1.0)

    X_tr = pipe.transform(train)
    assert int(X_tr["detour_ratio_gt_2_5"].sum()) == 12


def test_unfitted_and_empty_handling(small_train: pd.DataFrame) -> None:
    pipe = FeaturePipeline(mode="full")
    with pytest.raises(RuntimeError, match="fitted"):
        pipe.transform(small_train)

    pipe.fit(small_train, small_train[TARGET_COL])
    empty = small_train.iloc[:0].copy()
    X_empty = pipe.transform(empty)
    assert len(X_empty) == 0
    assert list(X_empty.columns) == pipe.get_feature_names_out()
