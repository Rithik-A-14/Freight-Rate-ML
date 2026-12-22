from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from freight_ml.config import (
    DECEMBER_INPUT_PATH,
    ID_COL,
    VALIDATION_PATH,
    VALIDATION_PRED_PATH,
)
from freight_ml.splits import PREDS_DIR, load_prediction_bundle

DEFAULT_BUNDLE_PATH = PREDS_DIR / "ensemble_final.npz"
EXPECTED_DEC_COLS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]


def write_submission_files(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    *,
    validation_path: Path = VALIDATION_PATH,
    val_output_path: Path = VALIDATION_PRED_PATH,
    dec_input_path: Path = DECEMBER_INPUT_PATH,
    dec_output_path: Path = DECEMBER_INPUT_PATH,
) -> tuple[Path, Path]:
    """Write validated submission CSVs from a standardized prediction `.npz` bundle."""
    bundle = load_prediction_bundle(bundle_path)

    # 1. validation_predictions.csv (exact order from validation.csv)
    val_df = pd.read_csv(validation_path, usecols=[ID_COL])
    expected_ids = val_df[ID_COL].astype(str).to_numpy()
    bundle_ids = np.asarray(bundle["val_load_id"], dtype=str)
    bundle_preds = np.asarray(bundle["val_pred"], dtype=np.float64)

    if not np.all(np.isfinite(bundle_preds)) or np.any(bundle_preds <= 0):
        raise ValueError("Bundle val_pred must contain strictly positive finite values.")

    if len(expected_ids) != len(bundle_ids):
        raise ValueError(
            f"Validation row count mismatch: expected {len(expected_ids)}, got {len(bundle_ids)}."
        )

    pred_map = dict(zip(bundle_ids, bundle_preds, strict=True))
    if set(expected_ids) != set(pred_map):
        raise ValueError("Bundle val_load_id set does not match validation.csv load_id set.")

    ordered_val_preds = np.array([pred_map[lid] for lid in expected_ids], dtype=np.float64)
    val_out = pd.DataFrame({
        "load_id": expected_ids,
        "predicted_rate": np.round(ordered_val_preds, 4),
    })
    val_output_path.parent.mkdir(parents=True, exist_ok=True)
    val_out.to_csv(val_output_path, index=False)

    # 2. december-chart-inputs.csv (preserve exact 7 columns, fixed inputs & date strings)
    dec_df = pd.read_csv(dec_input_path)
    if list(dec_df.columns) != EXPECTED_DEC_COLS:
        raise ValueError(f"Unexpected December columns: {list(dec_df.columns)}")

    dec_dates_raw = dec_df["date"].astype(str).str.strip().to_numpy()
    dec_dates_norm = pd.to_datetime(dec_dates_raw, errors="raise").strftime("%Y-%m-%d").to_numpy()
    bundle_dec_dates = (
        pd.to_datetime(np.asarray(bundle["dec_date"], dtype=str), errors="raise")
        .strftime("%Y-%m-%d")
        .to_numpy()
    )
    bundle_dec_preds = np.asarray(bundle["dec_pred"], dtype=np.float64)

    if not np.all(np.isfinite(bundle_dec_preds)) or np.any(bundle_dec_preds <= 0):
        raise ValueError("Bundle dec_pred must contain strictly positive finite values.")

    dec_map = dict(zip(bundle_dec_dates, bundle_dec_preds, strict=True))
    if set(dec_dates_norm) != set(dec_map):
        raise ValueError("Bundle dec_date set does not match december-chart-inputs.csv dates.")

    ordered_dec_preds = np.array([dec_map[d] for d in dec_dates_norm], dtype=np.float64)
    dec_out = dec_df.copy()
    dec_out["predicted_rate"] = np.round(ordered_dec_preds, 4)
    dec_output_path.parent.mkdir(parents=True, exist_ok=True)
    dec_out.to_csv(dec_output_path, index=False)

    return val_output_path, dec_output_path


def main() -> None:
    val_path, dec_path = write_submission_files()
    val_df = pd.read_csv(val_path)
    dec_df = pd.read_csv(dec_path)
    print(
        f"Wrote {val_path.name}: {len(val_df):,} rows "
        f"[min={val_df['predicted_rate'].min():.2f}, "
        f"med={val_df['predicted_rate'].median():.2f}, "
        f"max={val_df['predicted_rate'].max():.2f}]"
    )
    print(
        f"Wrote {dec_path.name}: {len(dec_df)} rows "
        f"[min={dec_df['predicted_rate'].min():.2f}, "
        f"med={dec_df['predicted_rate'].median():.2f}, "
        f"max={dec_df['predicted_rate'].max():.2f}]"
    )


if __name__ == "__main__":
    main()
