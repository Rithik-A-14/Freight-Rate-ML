from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from freight_ml.config import CV_VAL_MONTHS, DATE_COL, HOLDOUT_END, HOLDOUT_START, ROOT_DIR

PREDS_DIR = ROOT_DIR / "artifacts" / "preds"

PRED_BUNDLE_KEYS = (
    "cv_idx",
    "cv_pred",
    "holdout_idx",
    "holdout_pred",
    "val_load_id",
    "val_pred",
    "dec_date",
    "dec_pred",
    "model_name",
    "feature_mode",
    "mlflow_run_id",
)


@dataclass(frozen=True)
class TemporalFold:
    """Strictly causal train/validation split using positional row indices."""

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_start: str
    train_end: str
    val_start: str
    val_end: str


def _parse_dates(df: pd.DataFrame, date_col: str) -> pd.Series:
    if date_col not in df.columns:
        raise KeyError(f"Missing date column: {date_col!r}")
    return pd.to_datetime(df[date_col], errors="raise")


def _build_fold(
    name: str,
    dates: pd.Series,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
) -> TemporalFold:
    train_idx = np.flatnonzero(train_mask).astype(np.int64)
    val_idx = np.flatnonzero(val_mask).astype(np.int64)
    if train_idx.size == 0:
        raise ValueError(f"Fold {name!r} has an empty training split.")
    if val_idx.size == 0:
        raise ValueError(f"Fold {name!r} has an empty validation split.")

    train_dates = dates.iloc[train_idx]
    val_dates = dates.iloc[val_idx]
    if train_dates.max() >= val_dates.min():
        raise ValueError(
            f"Temporal leakage in fold {name!r}: "
            f"train_max={train_dates.max().date()} >= val_min={val_dates.min().date()}"
        )

    return TemporalFold(
        name=name,
        train_idx=train_idx,
        val_idx=val_idx,
        train_start=str(train_dates.min().date()),
        train_end=str(train_dates.max().date()),
        val_start=str(val_dates.min().date()),
        val_end=str(val_dates.max().date()),
    )


def make_holdout_split(
    df: pd.DataFrame,
    holdout_start: str = HOLDOUT_START,
    holdout_end: str = HOLDOUT_END,
    date_col: str = DATE_COL,
) -> TemporalFold:
    """Create the primary 2-month future holdout split (default: 2025-09..2025-10)."""
    dates = _parse_dates(df, date_col)
    start_ts = pd.Timestamp(holdout_start)
    end_ts = pd.Timestamp(holdout_end)
    train_mask = (dates < start_ts).to_numpy()
    val_mask = ((dates >= start_ts) & (dates <= end_ts)).to_numpy()
    name = f"holdout_{start_ts.strftime('%Y-%m')}_{end_ts.strftime('%Y-%m')}"
    return _build_fold(name=name, dates=dates, train_mask=train_mask, val_mask=val_mask)


def make_expanding_cv_splits(
    df: pd.DataFrame,
    val_months: Sequence[str] = CV_VAL_MONTHS,
    date_col: str = DATE_COL,
) -> list[TemporalFold]:
    """Create expanding-window monthly CV folds (default: 2025-06..2025-10)."""
    dates = _parse_dates(df, date_col)
    periods = dates.dt.to_period("M")
    folds: list[TemporalFold] = []
    for month_str in val_months:
        val_period = pd.Period(month_str, freq="M")
        train_mask = (periods < val_period).to_numpy()
        val_mask = (periods == val_period).to_numpy()
        folds.append(
            _build_fold(name=month_str, dates=dates, train_mask=train_mask, val_mask=val_mask)
        )
    return folds


def assert_no_temporal_leakage(
    df: pd.DataFrame,
    folds: Sequence[TemporalFold],
    date_col: str = DATE_COL,
) -> None:
    """Validate disjointness and strict causal ordering for all folds."""
    dates = _parse_dates(df, date_col)
    for fold in folds:
        if np.intersect1d(fold.train_idx, fold.val_idx).size > 0:
            raise ValueError(f"Overlapping train/val indices in fold {fold.name!r}.")
        train_max = dates.iloc[fold.train_idx].max()
        val_min = dates.iloc[fold.val_idx].min()
        if train_max >= val_min:
            raise ValueError(
                f"Temporal leakage in fold {fold.name!r}: "
                f"train_max={train_max.date()} >= val_min={val_min.date()}"
            )


def get_cv_oof_index(folds: Sequence[TemporalFold]) -> np.ndarray:
    """Return sorted unique positional indices covered by CV validation folds."""
    if not folds:
        raise ValueError("folds must be non-empty.")
    all_val = np.concatenate([fold.val_idx for fold in folds]).astype(np.int64)
    if np.unique(all_val).size != all_val.size:
        raise ValueError("Duplicate validation indices found across CV folds.")
    return np.sort(all_val)


def save_prediction_bundle(
    path: Path,
    *,
    cv_idx: np.ndarray,
    cv_pred: np.ndarray,
    holdout_idx: np.ndarray,
    holdout_pred: np.ndarray,
    val_load_id: np.ndarray,
    val_pred: np.ndarray,
    dec_date: np.ndarray,
    dec_pred: np.ndarray,
    model_name: str,
    feature_mode: str = "full",
    mlflow_run_id: str = "",
) -> Path:
    """Save standardized prediction arrays to a compressed `.npz` bundle."""
    cv_idx_arr = np.asarray(cv_idx, dtype=np.int64)
    cv_pred_arr = np.asarray(cv_pred, dtype=np.float64)
    holdout_idx_arr = np.asarray(holdout_idx, dtype=np.int64)
    holdout_pred_arr = np.asarray(holdout_pred, dtype=np.float64)
    val_id_arr = np.asarray(val_load_id, dtype=str)
    val_pred_arr = np.asarray(val_pred, dtype=np.float64)
    dec_date_arr = np.asarray(dec_date, dtype=str)
    dec_pred_arr = np.asarray(dec_pred, dtype=np.float64)

    for label, idx_arr, pred_arr in (
        ("cv", cv_idx_arr, cv_pred_arr),
        ("holdout", holdout_idx_arr, holdout_pred_arr),
        ("val", val_id_arr, val_pred_arr),
        ("dec", dec_date_arr, dec_pred_arr),
    ):
        if idx_arr.shape[0] != pred_arr.shape[0]:
            raise ValueError(f"{label} length mismatch: {idx_arr.shape[0]} vs {pred_arr.shape[0]}")
        if not np.all(np.isfinite(pred_arr)):
            raise ValueError(f"{label} predictions contain non-finite values.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cv_idx=cv_idx_arr,
        cv_pred=cv_pred_arr,
        holdout_idx=holdout_idx_arr,
        holdout_pred=holdout_pred_arr,
        val_load_id=val_id_arr,
        val_pred=val_pred_arr,
        dec_date=dec_date_arr,
        dec_pred=dec_pred_arr,
        model_name=np.asarray(model_name, dtype=str),
        feature_mode=np.asarray(feature_mode, dtype=str),
        mlflow_run_id=np.asarray(mlflow_run_id, dtype=str),
    )
    return path


def load_prediction_bundle(path: Path) -> dict[str, np.ndarray]:
    """Load and validate a standardized prediction `.npz` bundle."""
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in PRED_BUNDLE_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"Prediction bundle {path} missing keys: {missing}")
        return {k: data[k] for k in PRED_BUNDLE_KEYS}
