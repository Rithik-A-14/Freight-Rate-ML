from __future__ import annotations

import numpy as np
import pandas as pd

from freight_ml.data import (
    attach_city_coords,
    audit_dataframe,
    build_city_coord_lookup,
    detect_drift,
    haversine_miles,
    load_raw_data,
)


def test_load_raw_data_shapes_and_schemas() -> None:
    train, val, dec = load_raw_data()
    assert len(train) == 48_000
    assert len(val) == 12_000
    assert len(dec) == 31
    assert train["date"].max() < val["date"].min()
    assert dec["date"].min() == pd.Timestamp("2025-12-01")
    assert dec["date"].max() == pd.Timestamp("2025-12-31")


def test_haversine_miles_known_pair() -> None:
    # Approx NYC -> LA ~ 2,445 miles
    d = haversine_miles(
        np.array([40.7128]), np.array([-74.0060]), np.array([34.0522]), np.array([-118.2437])
    )
    assert 2400.0 < d[0] < 2500.0


def test_city_coord_lookup_covers_december_lane() -> None:
    train, _, dec = load_raw_data()
    lookup = build_city_coord_lookup(train)
    dec_with_coords = attach_city_coords(dec, lookup)
    coord_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    assert dec_with_coords[coord_cols].notna().all().all()


def test_audit_and_drift_reports() -> None:
    train, val, _ = load_raw_data()
    train_audit = audit_dataframe(train, "train")
    val_audit = audit_dataframe(val, "validation")
    drift = detect_drift(train, val)

    assert train_audit["duplicate_load_ids"] == 0
    assert val_audit["duplicate_load_ids"] == 0
    assert train_audit["posted_rate_stats"]["non_positive"] == 0
    assert "unseen_lanes_count" in drift
