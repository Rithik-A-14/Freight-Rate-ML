from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from freight_ml.config import (
    DECEMBER_INPUT_PATH,
    TARGET_COL,
    TRAIN_PATH,
    VALIDATION_PATH,
)

EXPECTED_TRAIN_COLS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]

EXPECTED_VAL_COLS = EXPECTED_TRAIN_COLS[:-1]
EXPECTED_DEC_COLS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]


def haversine_miles(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Great-circle distance in statute miles."""
    r_miles = 3958.7613
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_miles * c


def load_raw_data(
    train_path: Path = TRAIN_PATH,
    val_path: Path = VALIDATION_PATH,
    dec_path: Path = DECEMBER_INPUT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CSVs, parse dates, and validate exact expected schemas."""
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    dec = pd.read_csv(dec_path)

    if list(train.columns) != EXPECTED_TRAIN_COLS:
        raise ValueError(f"Unexpected train columns: {list(train.columns)}")
    if list(val.columns) != EXPECTED_VAL_COLS:
        raise ValueError(f"Unexpected validation columns: {list(val.columns)}")
    if list(dec.columns) != EXPECTED_DEC_COLS:
        raise ValueError(f"Unexpected December columns: {list(dec.columns)}")

    for df in (train, val, dec):
        df["date"] = pd.to_datetime(df["date"], errors="raise")

    return train, val, dec


def build_city_coord_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic median (lat, lon) per city from training data only."""
    pickup = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    combined = pd.concat([pickup, delivery], ignore_index=True)
    return combined.groupby("city", as_index=True)[["lat", "lon"]].median()


def attach_city_coords(df: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """Attach pickup/delivery lat/lon from a training-derived city lookup."""
    out = df.copy()
    out["pickup_lat"] = out["pickup"].map(lookup["lat"])
    out["pickup_lon"] = out["pickup"].map(lookup["lon"])
    out["delivery_lat"] = out["delivery"].map(lookup["lat"])
    out["delivery_lon"] = out["delivery"].map(lookup["lon"])
    return out


def audit_dataframe(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Run comprehensive automated data-quality audit."""
    report: dict[str, Any] = {
        "name": name,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
    }

    if "load_id" in df.columns:
        report["duplicate_load_ids"] = int(df["load_id"].duplicated().sum())

    if {"pickup", "delivery"}.issubset(df.columns):
        report["n_pickups"] = int(df["pickup"].nunique())
        report["n_deliveries"] = int(df["delivery"].nunique())
        report["n_lanes"] = int((df["pickup"] + "->" + df["delivery"]).nunique())
        report["same_city_loads"] = int((df["pickup"] == df["delivery"]).sum())

    if "equipment" in df.columns:
        report["equipment_counts"] = {
            str(k): int(v) for k, v in df["equipment"].value_counts().items()
        }

    for col in ("distance", "weight", "market_index", "quote_signal", TARGET_COL):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            report[f"{col}_stats"] = {
                "min": round(float(s.min()), 4),
                "p01": round(float(s.quantile(0.01)), 4),
                "median": round(float(s.median()), 4),
                "p99": round(float(s.quantile(0.99)), 4),
                "max": round(float(s.max()), 4),
                "non_positive": int((s <= 0).sum()),
            }

    if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance"}.issubset(
        df.columns
    ):
        hav = haversine_miles(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        ratio = df["distance"].to_numpy() / np.maximum(hav, 1e-6)
        report["distance_vs_haversine_ratio"] = {
            "p01": round(float(np.nanquantile(ratio, 0.01)), 3),
            "median": round(float(np.nanmedian(ratio)), 3),
            "p99": round(float(np.nanquantile(ratio, 0.99)), 3),
            "gt_2_5x": int((ratio > 2.5).sum()),
            "lt_0_8x": int((ratio < 0.8).sum()),
        }

    if TARGET_COL in df.columns:
        rpm = df[TARGET_COL] / np.maximum(df["distance"], 1e-6)
        report["rate_per_mile_stats"] = {
            "min": round(float(rpm.min()), 4),
            "p01": round(float(rpm.quantile(0.01)), 4),
            "median": round(float(rpm.median()), 4),
            "p99": round(float(rpm.quantile(0.99)), 4),
            "max": round(float(rpm.max()), 4),
        }

    return report


@dataclass(frozen=True)
class CleanConfig:
    """Data-cleaning rules learned strictly on the training fold."""

    weight_floor: float = 1_000.0
    weight_cap: float = 80_000.0
    add_missing_indicators: bool = True


def detect_drift(train: pd.DataFrame, val: pd.DataFrame) -> dict[str, Any]:
    """Compare categorical coverage and numeric shifts between train and validation."""
    train_lanes = set((train["pickup"] + "->" + train["delivery"]).unique())
    val_lanes = set((val["pickup"] + "->" + val["delivery"]).unique())
    unseen_pickups = sorted(set(val["pickup"].unique()) - set(train["pickup"].unique()))
    unseen_deliveries = sorted(set(val["delivery"].unique()) - set(train["delivery"].unique()))
    unseen_equipment = sorted(set(val["equipment"].unique()) - set(train["equipment"].unique()))
    unseen_lanes = len(val_lanes - train_lanes)
    val_in_unseen_lanes = int(
        (~(val["pickup"] + "->" + val["delivery"]).isin(train_lanes)).sum()
    )
    return {
        "unseen_pickups": unseen_pickups,
        "unseen_deliveries": unseen_deliveries,
        "unseen_equipment": unseen_equipment,
        "unseen_lanes_count": unseen_lanes,
        "val_rows_in_unseen_lanes": val_in_unseen_lanes,
        "train_market_index_mean": round(float(train["market_index"].mean()), 5),
        "val_market_index_mean": round(float(val["market_index"].mean()), 5),
        "train_quote_signal_mean": round(float(train["quote_signal"].mean()), 5),
        "val_quote_signal_mean": round(float(val["quote_signal"].mean()), 5),
    }
