from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import r2_score


def _validate_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(f"Expected 1D arrays, got shapes {yt.shape} and {yp.shape}.")
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError(f"Expected equal non-empty lengths, got {yt.size} and {yp.size}.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must contain only finite values.")
    return yt, yp


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error in target units ($)."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error in target units ($)."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(yp - yt)))


def mape(y_true: ArrayLike, y_pred: ArrayLike, eps: float = 1e-6) -> float:
    """Mean absolute percentage error (0..100 scale)."""
    yt, yp = _validate_pair(y_true, y_pred)
    denom = np.maximum(np.abs(yt), eps)
    return float(np.mean(np.abs((yt - yp) / denom)) * 100.0)


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination (R^2). Returns NaN for fewer than 2 samples."""
    yt, yp = _validate_pair(y_true, y_pred)
    if yt.size < 2:
        return float("nan")
    return float(r2_score(yt, yp))


def regression_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%), and R^2 for regression predictions."""
    yt, yp = _validate_pair(y_true, y_pred)
    return {
        "rmse": rmse(yt, yp),
        "mae": mae(yt, yp),
        "mape": mape(yt, yp),
        "r2": r2(yt, yp),
    }


def _make_slice_row(
    group: str,
    value: str,
    yt: np.ndarray,
    yp: np.ndarray,
) -> dict[str, float | int | str]:
    m = regression_metrics(yt, yp)
    return {
        "slice_group": group,
        "slice_value": value,
        "n": int(yt.size),
        "rmse": round(m["rmse"], 4),
        "mae": round(m["mae"], 4),
        "mape": round(m["mape"], 4),
        "r2": round(m["r2"], 6) if np.isfinite(m["r2"]) else float("nan"),
        "bias": round(float(np.mean(yp - yt)), 4),
    }


def slice_diagnostics(
    df: pd.DataFrame,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    train_df: pd.DataFrame | None = None,
    by: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute regression metrics overall and across operational/drift slices."""
    yt, yp = _validate_pair(y_true, y_pred)
    if len(df) != yt.size:
        raise ValueError(f"df length ({len(df)}) != y_true length ({yt.size}).")

    rows: list[dict[str, float | int | str]] = [_make_slice_row("overall", "all", yt, yp)]
    slice_cols: dict[str, pd.Series] = {}

    if by is not None:
        for col in by:
            if col in df.columns:
                slice_cols[col] = df[col].astype(str)
    else:
        if "equipment" in df.columns:
            slice_cols["equipment"] = df["equipment"].astype(str)
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce")
            slice_cols["month"] = dates.dt.to_period("M").astype(str)
        if "distance" in df.columns:
            bins = [-np.inf, 300.0, 750.0, 1500.0, np.inf]
            labels = ["short_<300", "medium_300_750", "long_750_1500", "xlong_>=1500"]
            slice_cols["distance_bin"] = pd.cut(
                df["distance"], bins=bins, labels=labels, right=False
            ).astype(str)
        if "weight" in df.columns:
            slice_cols["weight_flag"] = np.where(
                df["weight"].isna(),
                "missing",
                np.where(df["weight"] < 0, "negative", "positive"),
            )
            slice_cols["weight_flag"] = pd.Series(slice_cols["weight_flag"], index=df.index)

    if train_df is not None and {"pickup", "delivery"}.issubset(df.columns):
        train_lanes = set((train_df["pickup"] + "->" + train_df["delivery"]).unique())
        train_cities = set(train_df["pickup"].unique()) | set(train_df["delivery"].unique())
        val_lanes = df["pickup"] + "->" + df["delivery"]
        slice_cols["lane_seen"] = pd.Series(
            np.where(val_lanes.isin(train_lanes), "seen_lane", "unseen_lane"),
            index=df.index,
        )
        either_unseen = ~df["pickup"].isin(train_cities) | ~df["delivery"].isin(train_cities)
        slice_cols["city_seen"] = pd.Series(
            np.where(either_unseen, "has_unseen_city", "both_seen_cities"),
            index=df.index,
        )

    for group_name, series in slice_cols.items():
        vals = series.reset_index(drop=True)
        for val in sorted(vals.dropna().unique()):
            mask = (vals == val).to_numpy()
            if mask.any():
                rows.append(_make_slice_row(group_name, str(val), yt[mask], yp[mask]))

    return pd.DataFrame(rows)
