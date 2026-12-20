"""Leak-free feature engineering pipeline for freight rate prediction.

Supports two modes:
- ``mode="full"``: uses lat/lon, distance, weight, equipment, date, spatial features,
  in-fold smoothed hierarchical target encodings, spatial KNN target stats, and
  optional ``market_index`` / ``quote_signal`` features.
- ``mode="reduced"``: uses ONLY columns available in ``december-chart-inputs.csv``
  (``pickup``, ``delivery``, ``distance``, ``equipment``, ``weight``, ``date``) plus a
  training-derived city coordinate lookup.

Key empirical findings encoded in defaults:
1. Negative weights (292 train, 145 val) are sign-flip corruptions whose ``abs(weight)``
   matches the positive weight distribution (5,000-47,500 lbs). Default treatment takes
   ``abs(weight)`` while preserving ``weight_was_negative`` as an explicit binary flag.
2. ``quote_signal`` undergoes severe monthly regime shifts in ``train-test.csv``:
   - Jan/Feb/Mar/Jun/Sep: ``quote_signal ~= rpm`` (corr +0.45 to +0.49)
   - Apr/May/Jul/Oct: ``quote_signal ~= 4.15 - rpm`` (corr -0.43 to -0.47)
   - Aug: near-uncorrelated noise (mean 2.052, std 0.223, corr -0.014)
   Validation (Nov/Dec) exhibits the Aug-like distribution (mean ~2.051, std ~0.220).
   Therefore ``use_quote_signal`` defaults to ``False`` to avoid catastrophic drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

from freight_ml.config import SEED
from freight_ml.data import build_city_coord_lookup, haversine_miles

EQUIPMENT_CATEGORIES: tuple[str, ...] = ("Dry Van", "Flatbed", "Reefer")

# 2025 US Federal Holidays (+ adjacent year boundaries for Nov-Dec / Jan proximity)
US_HOLIDAYS: tuple[pd.Timestamp, ...] = (
    pd.Timestamp("2024-12-25"),
    pd.Timestamp("2025-01-01"),
    pd.Timestamp("2025-01-20"),
    pd.Timestamp("2025-02-17"),
    pd.Timestamp("2025-05-26"),
    pd.Timestamp("2025-06-19"),
    pd.Timestamp("2025-07-04"),
    pd.Timestamp("2025-09-01"),
    pd.Timestamp("2025-10-13"),
    pd.Timestamp("2025-11-11"),
    pd.Timestamp("2025-11-27"),
    pd.Timestamp("2025-12-25"),
    pd.Timestamp("2026-01-01"),
)

THANKSGIVING_2025 = pd.Timestamp("2025-11-27")
CHRISTMAS_2025 = pd.Timestamp("2025-12-25")
NEW_YEAR_2025 = pd.Timestamp("2025-01-01")
NEW_YEAR_2026 = pd.Timestamp("2026-01-01")


def _bearing_sin_cos(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute initial great-circle bearing sin/cos from pickup to delivery."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlon = lon2_r - lon1_r
    y = np.sin(dlon) * np.cos(lat2_r)
    x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


def _min_distance_to_hubs(
    lat: np.ndarray,
    lon: np.ndarray,
    hub_lats: np.ndarray,
    hub_lons: np.ndarray,
) -> np.ndarray:
    """Compute minimum haversine distance (miles) from each point to nearest hub."""
    dists = [
        haversine_miles(lat, lon, np.full_like(lat, hlat), np.full_like(lon, hlon))
        for hlat, hlon in zip(hub_lats, hub_lons, strict=True)
    ]
    return np.min(np.column_stack(dists), axis=1)


def _compute_calendar_features(dates: pd.Series) -> dict[str, np.ndarray]:
    """Build deterministic calendar and 2025 US federal holiday features."""
    dt = pd.to_datetime(dates, errors="raise")
    dow = dt.dt.dayofweek.to_numpy(dtype=np.float64)
    day_of_month = dt.dt.day.to_numpy(dtype=np.float64)
    days_in_month = dt.dt.days_in_month.to_numpy(dtype=np.float64)
    doy = dt.dt.dayofyear.to_numpy(dtype=np.float64)
    week = dt.dt.isocalendar().week.to_numpy(dtype=np.float64)
    month = dt.dt.month.to_numpy(dtype=np.float64)
    quarter = dt.dt.quarter.to_numpy(dtype=np.float64)

    # Convert to integer day ordinals for vectorized holiday distance
    date_ord = (dt.to_numpy(dtype="datetime64[D]") - np.datetime64("2025-01-01")).astype(np.float64)
    hol_ord = np.array(
        [
            (np.datetime64(h.date()) - np.datetime64("2025-01-01")).astype(np.float64)
            for h in US_HOLIDAYS
        ],
        dtype=np.float64,
    )
    diffs = date_ord[:, None] - hol_ord[None, :]  # positive = days since holiday
    abs_diffs = np.abs(diffs)
    days_to_nearest = np.min(abs_diffs, axis=1)

    next_diffs = np.where(diffs <= 0, -diffs, np.inf)
    days_to_next = np.clip(np.min(next_diffs, axis=1), 0.0, 60.0)
    prev_diffs = np.where(diffs >= 0, diffs, np.inf)
    days_since_prev = np.clip(np.min(prev_diffs, axis=1), 0.0, 60.0)

    tgiving_ord = float((THANKSGIVING_2025.date() - NEW_YEAR_2025.date()).days)
    xmas_ord = float((CHRISTMAS_2025.date() - NEW_YEAR_2025.date()).days)
    ny25_ord = 0.0
    ny26_ord = float((NEW_YEAR_2026.date() - NEW_YEAR_2025.date()).days)

    dist_tgiving = np.abs(date_ord - tgiving_ord)
    dist_xmas = np.abs(date_ord - xmas_ord)
    dist_ny = np.minimum(np.abs(date_ord - ny25_ord), np.abs(date_ord - ny26_ord))

    return {
        "dow": dow,
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        "is_weekend": (dow >= 5).astype(np.float64),
        "is_monday": (dow == 0).astype(np.float64),
        "is_friday": (dow == 4).astype(np.float64),
        "day_of_month": day_of_month,
        "is_month_start": (day_of_month <= 3).astype(np.float64),
        "is_month_end": ((days_in_month - day_of_month) < 3).astype(np.float64),
        "month": month,
        "quarter": quarter,
        "is_q4": (month >= 10).astype(np.float64),
        "week_of_year": week,
        "day_of_year": doy,
        "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
        "days_to_nearest_holiday": np.clip(days_to_nearest, 0.0, 60.0),
        "days_to_next_holiday": days_to_next,
        "days_since_prev_holiday": days_since_prev,
        "is_holiday": (days_to_nearest == 0).astype(np.float64),
        "is_holiday_window_3d": (days_to_nearest <= 3).astype(np.float64),
        "thanksgiving_proximity": np.exp(-((dist_tgiving / 3.0) ** 2)),
        "christmas_proximity": np.exp(-((dist_xmas / 4.0) ** 2)),
        "new_year_proximity": np.exp(-((dist_ny / 3.0) ** 2)),
        "is_thanksgiving_week": (dist_tgiving <= 3).astype(np.float64),
        "is_christmas_week": (dist_xmas <= 5).astype(np.float64),
        "is_new_year_week": (dist_ny <= 3).astype(np.float64),
    }


@dataclass
class _TargetEncState:
    """Learned target-encoding and spatial KNN statistics for one training fold."""

    global_rpm_mean: float
    equip_rpm: dict[str, float]
    pickup_rpm: dict[str, float]
    delivery_rpm: dict[str, float]
    lane_rpm: dict[str, float]
    lane_equip_rpm: dict[str, float]
    pickup_counts: dict[str, int]
    delivery_counts: dict[str, int]
    lane_counts: dict[str, int]
    pickup_cluster_rpm: dict[int, float]
    delivery_cluster_rpm: dict[int, float]
    cluster_pair_rpm: dict[str, float]
    knn_pickup: KNeighborsRegressor
    knn_delivery: KNeighborsRegressor
    knn_lane: KNeighborsRegressor


class FeaturePipeline:
    """Leak-free scikit-learn-style feature pipeline for freight rate prediction.

    All statistics (imputation medians, coordinate lookup, hub locations, KMeans
    clusters, smoothed hierarchical target encodings, and spatial KNN target stats)
    are learned strictly in ``fit(X_train, y_train)`` and applied read-only in
    ``transform(X)``.

    Parameters
    ----------
    mode:
        ``"full"`` for ``train-test.csv`` / ``validation.csv`` schemas, or
        ``"reduced"`` for ``december-chart-inputs.csv`` (no ``market_index``,
        ``quote_signal``, or input ``lat/lon``).
    use_market_index:
        Include ``market_index`` features when ``mode="full"`` (default ``True``).
    use_quote_signal:
        Include ``quote_signal`` features when ``mode="full"`` (default ``False``
        because of monthly sign-flip / regime shift documented at module top).
    weight_treatment:
        ``"abs"`` (recommended; negative weights are sign flips) or ``"impute"``
        (treat negative weights as missing and impute with train median).
    weight_floor, weight_cap:
        Clipping bounds for cleaned weight in lbs.
    n_clusters:
        Number of spatial KMeans clusters fit on unique training city coords.
    knn_k_city:
        Number of nearest training cities for pickup/delivery KNN target stats.
    knn_k_lane:
        Number of nearest training lanes in 4D coord space for lane KNN stats.
    smooth_equip, smooth_city, smooth_lane, smooth_lane_equip, smooth_cluster:
        Empirical-Bayes smoothing strengths for hierarchical target encoding.
    oof_splits:
        Number of CV folds used inside ``fit_transform`` to compute leak-free
        out-of-fold target-encoding / KNN features for training rows.
    seed:
        Random seed for KMeans and OOF splits.
    """

    def __init__(
        self,
        mode: Literal["full", "reduced"] = "full",
        use_market_index: bool = True,
        use_quote_signal: bool = False,
        weight_treatment: Literal["abs", "impute"] = "abs",
        weight_floor: float = 1_000.0,
        weight_cap: float = 80_000.0,
        n_clusters: int = 10,
        n_hubs: int = 8,
        knn_k_city: int = 5,
        knn_k_lane: int = 15,
        smooth_equip: float = 10.0,
        smooth_city: float = 20.0,
        smooth_lane: float = 15.0,
        smooth_lane_equip: float = 10.0,
        smooth_cluster: float = 25.0,
        oof_splits: int = 5,
        seed: int = SEED,
    ) -> None:
        if mode not in ("full", "reduced"):
            raise ValueError(f"mode must be 'full' or 'reduced', got {mode!r}")
        if weight_treatment not in ("abs", "impute"):
            raise ValueError(
                f"weight_treatment must be 'abs' or 'impute', got {weight_treatment!r}"
            )

        self.mode = mode
        self.use_market_index = use_market_index
        self.use_quote_signal = use_quote_signal
        self.weight_treatment = weight_treatment
        self.weight_floor = weight_floor
        self.weight_cap = weight_cap
        self.n_clusters = n_clusters
        self.n_hubs = n_hubs
        self.knn_k_city = knn_k_city
        self.knn_k_lane = knn_k_lane
        self.smooth_equip = smooth_equip
        self.smooth_city = smooth_city
        self.smooth_lane = smooth_lane
        self.smooth_lane_equip = smooth_lane_equip
        self.smooth_cluster = smooth_cluster
        self.oof_splits = oof_splits
        self.seed = seed

        self._fitted = False
        self.feature_columns_: list[str] = []
        self.city_coord_lookup_: pd.DataFrame | None = None
        self.global_lat_: float = 0.0
        self.global_lon_: float = 0.0
        self.centroid_lat_: float = 0.0
        self.centroid_lon_: float = 0.0
        self.hub_lats_: np.ndarray = np.array([], dtype=np.float64)
        self.hub_lons_: np.ndarray = np.array([], dtype=np.float64)
        self.kmeans_: KMeans | None = None
        self.weight_median_: float = 31_500.0
        self.market_index_median_: float = 1.0
        self.market_index_mean_: float = 1.0
        self.market_index_std_: float = 1.0
        self.quote_signal_median_: float = 2.05
        self._te_state: _TargetEncState | None = None

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fitted before calling transform().")

    def _resolve_coords(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.city_coord_lookup_ is not None
        if self.mode == "full" and {
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        }.issubset(df.columns):
            p_lat = pd.to_numeric(df["pickup_lat"], errors="coerce")
            p_lon = pd.to_numeric(df["pickup_lon"], errors="coerce")
            d_lat = pd.to_numeric(df["delivery_lat"], errors="coerce")
            d_lon = pd.to_numeric(df["delivery_lon"], errors="coerce")
            # Fallback to training lookup then global median if any coord is missing
            p_lat = p_lat.fillna(df["pickup"].map(self.city_coord_lookup_["lat"]))
            p_lon = p_lon.fillna(df["pickup"].map(self.city_coord_lookup_["lon"]))
            d_lat = d_lat.fillna(df["delivery"].map(self.city_coord_lookup_["lat"]))
            d_lon = d_lon.fillna(df["delivery"].map(self.city_coord_lookup_["lon"]))
        else:
            p_lat = df["pickup"].map(self.city_coord_lookup_["lat"])
            p_lon = df["pickup"].map(self.city_coord_lookup_["lon"])
            d_lat = df["delivery"].map(self.city_coord_lookup_["lat"])
            d_lon = df["delivery"].map(self.city_coord_lookup_["lon"])

        return (
            p_lat.fillna(self.global_lat_).to_numpy(dtype=np.float64),
            p_lon.fillna(self.global_lon_).to_numpy(dtype=np.float64),
            d_lat.fillna(self.global_lat_).to_numpy(dtype=np.float64),
            d_lon.fillna(self.global_lon_).to_numpy(dtype=np.float64),
        )

    def _fit_target_state(
        self,
        df: pd.DataFrame,
        y_arr: np.ndarray,
        p_lat: np.ndarray,
        p_lon: np.ndarray,
        d_lat: np.ndarray,
        d_lon: np.ndarray,
        p_cluster: np.ndarray,
        d_cluster: np.ndarray,
    ) -> _TargetEncState:
        dist_arr = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=np.float64)
        dist = np.maximum(dist_arr, 1.0)
        rpm = y_arr / dist
        global_mean = float(np.mean(rpm))

        work = pd.DataFrame(
            {
                "pickup": df["pickup"].astype(str).to_numpy(),
                "delivery": df["delivery"].astype(str).to_numpy(),
                "equipment": df["equipment"].astype(str).to_numpy(),
                "lane": (df["pickup"].astype(str) + "->" + df["delivery"].astype(str)).to_numpy(),
                "p_lat": p_lat,
                "p_lon": p_lon,
                "d_lat": d_lat,
                "d_lon": d_lon,
                "p_cluster": p_cluster,
                "d_cluster": d_cluster,
                "cluster_pair": [f"{a}->{b}" for a, b in zip(p_cluster, d_cluster, strict=True)],
                "rpm": rpm,
            }
        )
        work["lane_equip"] = work["lane"] + "|" + work["equipment"]

        def _smoothed_map(col: str, prior: float, m: float) -> tuple[dict, dict]:
            grp = work.groupby(col)["rpm"].agg(["sum", "count"])
            enc = (grp["sum"] + m * prior) / (grp["count"] + m)
            return enc.to_dict(), grp["count"].astype(int).to_dict()

        equip_rpm, _ = _smoothed_map("equipment", global_mean, self.smooth_equip)
        pickup_rpm, pickup_counts = _smoothed_map("pickup", global_mean, self.smooth_city)
        delivery_rpm, delivery_counts = _smoothed_map("delivery", global_mean, self.smooth_city)

        # Hierarchical lane encoding: prior = 0.5 * (pickup_te + delivery_te)
        lane_grp = work.groupby("lane").agg(
            rpm_sum=("rpm", "sum"),
            count=("rpm", "count"),
            pickup=("pickup", "first"),
            delivery=("delivery", "first"),
        )
        lane_prior = 0.5 * (
            lane_grp["pickup"].map(pickup_rpm).fillna(global_mean)
            + lane_grp["delivery"].map(delivery_rpm).fillna(global_mean)
        )
        lane_rpm = (
            (lane_grp["rpm_sum"] + self.smooth_lane * lane_prior)
            / (lane_grp["count"] + self.smooth_lane)
        ).to_dict()
        lane_counts = lane_grp["count"].astype(int).to_dict()

        # Hierarchical lane+equipment encoding: prior = lane_te
        le_grp = work.groupby("lane_equip").agg(
            rpm_sum=("rpm", "sum"),
            count=("rpm", "count"),
            lane=("lane", "first"),
        )
        le_prior = le_grp["lane"].map(lane_rpm).fillna(global_mean)
        lane_equip_rpm = (
            (le_grp["rpm_sum"] + self.smooth_lane_equip * le_prior)
            / (le_grp["count"] + self.smooth_lane_equip)
        ).to_dict()

        pickup_cluster_rpm, _ = _smoothed_map("p_cluster", global_mean, self.smooth_cluster)
        delivery_cluster_rpm, _ = _smoothed_map("d_cluster", global_mean, self.smooth_cluster)
        cluster_pair_rpm, _ = _smoothed_map("cluster_pair", global_mean, self.smooth_cluster)

        # Spatial KNN regressors on unique city/lane aggregates (fast & leak-free)
        p_city_agg = work.groupby("pickup", as_index=False).agg(
            lat=("p_lat", "median"), lon=("p_lon", "median"), rpm=("rpm", "mean")
        )
        d_city_agg = work.groupby("delivery", as_index=False).agg(
            lat=("d_lat", "median"), lon=("d_lon", "median"), rpm=("rpm", "mean")
        )
        lane_agg = work.groupby("lane", as_index=False).agg(
            p_lat=("p_lat", "median"),
            p_lon=("p_lon", "median"),
            d_lat=("d_lat", "median"),
            d_lon=("d_lon", "median"),
            rpm=("rpm", "mean"),
        )

        k_p = max(1, min(self.knn_k_city, len(p_city_agg)))
        k_d = max(1, min(self.knn_k_city, len(d_city_agg)))
        k_l = max(1, min(self.knn_k_lane, len(lane_agg)))

        knn_pickup = KNeighborsRegressor(n_neighbors=k_p, weights="distance")
        knn_pickup.fit(
            p_city_agg[["lat", "lon"]].to_numpy(dtype=np.float64),
            p_city_agg["rpm"].to_numpy(),
        )

        knn_delivery = KNeighborsRegressor(n_neighbors=k_d, weights="distance")
        knn_delivery.fit(
            d_city_agg[["lat", "lon"]].to_numpy(dtype=np.float64),
            d_city_agg["rpm"].to_numpy(),
        )

        knn_lane = KNeighborsRegressor(n_neighbors=k_l, weights="distance")
        knn_lane.fit(
            lane_agg[["p_lat", "p_lon", "d_lat", "d_lon"]].to_numpy(dtype=np.float64),
            lane_agg["rpm"].to_numpy(),
        )

        return _TargetEncState(
            global_rpm_mean=global_mean,
            equip_rpm=equip_rpm,
            pickup_rpm=pickup_rpm,
            delivery_rpm=delivery_rpm,
            lane_rpm=lane_rpm,
            lane_equip_rpm=lane_equip_rpm,
            pickup_counts=pickup_counts,
            delivery_counts=delivery_counts,
            lane_counts=lane_counts,
            pickup_cluster_rpm=pickup_cluster_rpm,
            delivery_cluster_rpm=delivery_cluster_rpm,
            cluster_pair_rpm=cluster_pair_rpm,
            knn_pickup=knn_pickup,
            knn_delivery=knn_delivery,
            knn_lane=knn_lane,
        )

    def _apply_target_state(
        self,
        df: pd.DataFrame,
        state: _TargetEncState,
        p_lat: np.ndarray,
        p_lon: np.ndarray,
        d_lat: np.ndarray,
        d_lon: np.ndarray,
        p_cluster: np.ndarray,
        d_cluster: np.ndarray,
        dist: np.ndarray,
    ) -> dict[str, np.ndarray]:
        pickup_s = df["pickup"].astype(str)
        delivery_s = df["delivery"].astype(str)
        equip_s = df["equipment"].astype(str)
        lane_s = pickup_s + "->" + delivery_s
        lane_equip_s = lane_s + "|" + equip_s
        cluster_pair_s = pd.Series(
            [f"{a}->{b}" for a, b in zip(p_cluster, d_cluster, strict=True)],
            index=df.index,
        )

        gm = state.global_rpm_mean
        te_equip = equip_s.map(state.equip_rpm).fillna(gm).to_numpy(dtype=np.float64)
        te_pickup = pickup_s.map(state.pickup_rpm).fillna(gm).to_numpy(dtype=np.float64)
        te_delivery = delivery_s.map(state.delivery_rpm).fillna(gm).to_numpy(dtype=np.float64)
        lane_fallback = 0.5 * (te_pickup + te_delivery)
        te_lane = (
            lane_s.map(state.lane_rpm)
            .fillna(pd.Series(lane_fallback, index=df.index))
            .to_numpy(dtype=np.float64)
        )
        te_lane_equip = (
            lane_equip_s.map(state.lane_equip_rpm)
            .fillna(pd.Series(te_lane, index=df.index))
            .to_numpy(dtype=np.float64)
        )

        p_cnt = pickup_s.map(state.pickup_counts).fillna(0).to_numpy(dtype=np.float64)
        d_cnt = delivery_s.map(state.delivery_counts).fillna(0).to_numpy(dtype=np.float64)
        l_cnt = lane_s.map(state.lane_counts).fillna(0).to_numpy(dtype=np.float64)

        te_p_clust = (
            pd.Series(p_cluster, index=df.index)
            .map(state.pickup_cluster_rpm)
            .fillna(gm)
            .to_numpy(dtype=np.float64)
        )
        te_d_clust = (
            pd.Series(d_cluster, index=df.index)
            .map(state.delivery_cluster_rpm)
            .fillna(gm)
            .to_numpy(dtype=np.float64)
        )
        te_c_pair = cluster_pair_s.map(state.cluster_pair_rpm).fillna(gm).to_numpy(dtype=np.float64)

        knn_p = state.knn_pickup.predict(np.column_stack([p_lat, p_lon])).astype(np.float64)
        knn_d = state.knn_delivery.predict(np.column_stack([d_lat, d_lon])).astype(np.float64)
        knn_l = state.knn_lane.predict(
            np.column_stack([p_lat, p_lon, d_lat, d_lon])
        ).astype(np.float64)

        return {
            "te_equip_rpm": te_equip,
            "te_pickup_rpm": te_pickup,
            "te_delivery_rpm": te_delivery,
            "te_lane_rpm": te_lane,
            "te_lane_equip_rpm": te_lane_equip,
            "te_pickup_cluster_rpm": te_p_clust,
            "te_delivery_cluster_rpm": te_d_clust,
            "te_cluster_pair_rpm": te_c_pair,
            "te_pickup_count_log": np.log1p(p_cnt),
            "te_delivery_count_log": np.log1p(d_cnt),
            "te_lane_count_log": np.log1p(l_cnt),
            "is_unseen_pickup": (p_cnt == 0).astype(np.float64),
            "is_unseen_delivery": (d_cnt == 0).astype(np.float64),
            "is_unseen_lane": (l_cnt == 0).astype(np.float64),
            "knn_pickup_rpm": knn_p,
            "knn_delivery_rpm": knn_d,
            "knn_lane_rpm": knn_l,
            "te_implied_rate": te_lane_equip * dist,
            "knn_implied_rate": knn_l * dist,
        }

    def _build_base_features(
        self,
        df: pd.DataFrame,
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        assert self.kmeans_ is not None
        p_lat, p_lon, d_lat, d_lon = self._resolve_coords(df)
        dist_raw = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=np.float64)
        dist = np.maximum(np.nan_to_num(dist_raw, nan=1.0, posinf=5000.0, neginf=1.0), 1.0)

        hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
        hav_safe = np.maximum(hav, 1.0)
        detour_raw = dist / hav_safe
        detour_clipped = np.clip(detour_raw, 0.5, 5.0)
        b_sin, b_cos = _bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)

        p_dist_centroid = haversine_miles(
            p_lat,
            p_lon,
            np.full_like(p_lat, self.centroid_lat_),
            np.full_like(p_lon, self.centroid_lon_),
        )
        d_dist_centroid = haversine_miles(
            d_lat,
            d_lon,
            np.full_like(d_lat, self.centroid_lat_),
            np.full_like(d_lon, self.centroid_lon_),
        )
        p_dist_hub = _min_distance_to_hubs(p_lat, p_lon, self.hub_lats_, self.hub_lons_)
        d_dist_hub = _min_distance_to_hubs(d_lat, d_lon, self.hub_lats_, self.hub_lons_)

        p_cluster = self.kmeans_.predict(np.column_stack([p_lat, p_lon])).astype(np.int64)
        d_cluster = self.kmeans_.predict(np.column_stack([d_lat, d_lon])).astype(np.int64)

        # Weight cleaning (fit strictly on train fold)
        w_raw = pd.to_numeric(df["weight"], errors="coerce").to_numpy(dtype=np.float64)
        w_missing = np.isnan(w_raw).astype(np.float64)
        w_was_neg = (np.nan_to_num(w_raw, nan=0.0) < 0.0).astype(np.float64)
        if self.weight_treatment == "abs":
            w_clean = np.where(np.isnan(w_raw), self.weight_median_, np.abs(w_raw))
        else:
            w_clean = np.where(np.isnan(w_raw) | (w_raw <= 0.0), self.weight_median_, w_raw)
        w_clean = np.clip(w_clean, self.weight_floor, self.weight_cap)

        feats: dict[str, np.ndarray] = {
            "distance": dist,
            "log1p_distance": np.log1p(dist),
            "sqrt_distance": np.sqrt(dist),
            "inv_distance": 100.0 / dist,
            "pickup_lat": p_lat,
            "pickup_lon": p_lon,
            "delivery_lat": d_lat,
            "delivery_lon": d_lon,
            "haversine_miles": hav,
            "detour_ratio": detour_clipped,
            "detour_ratio_gt_2_5": (detour_raw > 2.5).astype(np.float64),
            "detour_excess_miles": np.clip(dist - hav, -500.0, 2000.0),
            "delta_lat": d_lat - p_lat,
            "delta_lon": d_lon - p_lon,
            "abs_delta_lat": np.abs(d_lat - p_lat),
            "abs_delta_lon": np.abs(d_lon - p_lon),
            "midpoint_lat": 0.5 * (p_lat + d_lat),
            "midpoint_lon": 0.5 * (p_lon + d_lon),
            "bearing_sin": b_sin,
            "bearing_cos": b_cos,
            "pickup_dist_to_centroid": p_dist_centroid,
            "delivery_dist_to_centroid": d_dist_centroid,
            "pickup_dist_to_nearest_hub": p_dist_hub,
            "delivery_dist_to_nearest_hub": d_dist_hub,
            "pickup_cluster_id": p_cluster.astype(np.float64),
            "delivery_cluster_id": d_cluster.astype(np.float64),
            "same_cluster": (p_cluster == d_cluster).astype(np.float64),
            "weight_clean": w_clean,
            "log1p_weight": np.log1p(w_clean),
            "weight_missing": w_missing,
            "weight_was_negative": w_was_neg,
            "weight_per_mile": w_clean / dist,
        }

        # Fixed equipment one-hot encoding
        eq_s = df["equipment"].astype(str).to_numpy()
        for cat in EQUIPMENT_CATEGORIES:
            col = "equipment_" + cat.lower().replace(" ", "_")
            feats[col] = (eq_s == cat).astype(np.float64)

        # Calendar & 2025 US federal holiday features
        feats.update(_compute_calendar_features(df["date"]))

        # Full-mode optional market_index and quote_signal features
        if self.mode == "full" and self.use_market_index and "market_index" in df.columns:
            mi_raw = pd.to_numeric(df["market_index"], errors="coerce").to_numpy(dtype=np.float64)
            mi_missing = np.isnan(mi_raw).astype(np.float64)
            mi_clean = np.where(np.isnan(mi_raw), self.market_index_median_, mi_raw)
            mi_z = (mi_clean - self.market_index_mean_) / max(self.market_index_std_, 1e-6)
            feats["market_index"] = mi_clean
            feats["market_index_missing"] = mi_missing
            feats["market_index_z"] = mi_z
            feats["market_index_x_distance"] = mi_clean * dist

        if self.mode == "full" and self.use_quote_signal and "quote_signal" in df.columns:
            qs_raw = pd.to_numeric(df["quote_signal"], errors="coerce").to_numpy(dtype=np.float64)
            qs_missing = np.isnan(qs_raw).astype(np.float64)
            qs_clean = np.where(np.isnan(qs_raw), self.quote_signal_median_, qs_raw)
            feats["quote_signal"] = qs_clean
            feats["quote_signal_missing"] = qs_missing
            feats["quote_signal_x_distance"] = qs_clean * dist

        return feats, p_lat, p_lon, d_lat, d_lon, p_cluster, d_cluster, dist

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> FeaturePipeline:
        """Fit all imputers, spatial structures, and target encoders on training data."""
        y_arr = np.asarray(y, dtype=np.float64)
        if len(X) != len(y_arr):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y_arr)}")
        if len(X) == 0:
            raise ValueError("Cannot fit FeaturePipeline on an empty DataFrame.")

        # City coordinate lookup from training data only
        self.city_coord_lookup_ = build_city_coord_lookup(X)
        self.global_lat_ = float(self.city_coord_lookup_["lat"].median())
        self.global_lon_ = float(self.city_coord_lookup_["lon"].median())
        self.centroid_lat_ = float(self.city_coord_lookup_["lat"].mean())
        self.centroid_lon_ = float(self.city_coord_lookup_["lon"].mean())

        # Top-N busiest cities in training fold act as geographic hubs
        city_counts = (
            pd.concat([X["pickup"].astype(str), X["delivery"].astype(str)], ignore_index=True)
            .value_counts()
        )
        top_hubs = [c for c in city_counts.index if c in self.city_coord_lookup_.index][
            : self.n_hubs
        ]
        self.hub_lats_ = self.city_coord_lookup_.loc[top_hubs, "lat"].to_numpy(dtype=np.float64)
        self.hub_lons_ = self.city_coord_lookup_.loc[top_hubs, "lon"].to_numpy(dtype=np.float64)

        # Spatial KMeans fit on unique training cities
        city_coords = self.city_coord_lookup_[["lat", "lon"]].to_numpy(dtype=np.float64)
        n_clust = max(1, min(self.n_clusters, len(city_coords)))
        self.kmeans_ = KMeans(n_clusters=n_clust, random_state=self.seed, n_init=10)
        self.kmeans_.fit(city_coords)

        # Weight median computed on positive / abs non-null values in training fold
        w_raw = pd.to_numeric(X["weight"], errors="coerce").dropna()
        if len(w_raw) > 0:
            w_vals = w_raw.abs() if self.weight_treatment == "abs" else w_raw[w_raw > 0]
            self.weight_median_ = float(w_vals.median()) if len(w_vals) > 0 else 31_500.0
        else:
            self.weight_median_ = 31_500.0

        # Market index & quote signal stats (full mode only)
        if self.mode == "full" and "market_index" in X.columns:
            mi = pd.to_numeric(X["market_index"], errors="coerce").dropna()
            if len(mi) > 0:
                self.market_index_median_ = float(mi.median())
                self.market_index_mean_ = float(mi.mean())
                self.market_index_std_ = float(mi.std(ddof=0)) or 1.0
        if self.mode == "full" and "quote_signal" in X.columns:
            qs = pd.to_numeric(X["quote_signal"], errors="coerce").dropna()
            if len(qs) > 0:
                self.quote_signal_median_ = float(qs.median())

        # Fit target encoders and spatial KNN regressors on full training fold
        p_lat, p_lon, d_lat, d_lon = self._resolve_coords(X)
        p_cluster = self.kmeans_.predict(np.column_stack([p_lat, p_lon])).astype(np.int64)
        d_cluster = self.kmeans_.predict(np.column_stack([d_lat, d_lon])).astype(np.int64)
        self._te_state = self._fit_target_state(
            X, y_arr, p_lat, p_lon, d_lat, d_lon, p_cluster, d_cluster
        )
        self._fitted = True

        # Capture canonical ordered feature names
        sample_out = self.transform(X.iloc[:1])
        self.feature_columns_ = list(sample_out.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform a DataFrame using strictly training-fitted statistics."""
        self._check_fitted()
        assert self._te_state is not None

        if len(X) == 0:
            return pd.DataFrame(columns=self.feature_columns_, index=X.index, dtype=np.float64)

        feats, p_lat, p_lon, d_lat, d_lon, p_cluster, d_cluster, dist = self._build_base_features(X)
        te_feats = self._apply_target_state(
            X, self._te_state, p_lat, p_lon, d_lat, d_lon, p_cluster, d_cluster, dist
        )
        feats.update(te_feats)

        out = pd.DataFrame(feats, index=X.index, dtype=np.float64)
        out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if self.feature_columns_:
            out = out[self.feature_columns_]
        return out

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        use_oof_te: bool = True,
    ) -> pd.DataFrame:
        """Fit pipeline on ``(X, y)`` and transform ``X``.

        When ``use_oof_te=True`` (default), target-encoding and spatial KNN target
        features for training rows are computed out-of-fold via K-Fold CV to prevent
        in-sample target overfitting. The stored pipeline state is always fitted on
        the full ``(X, y)`` for subsequent ``transform(X_val)`` calls.
        """
        self.fit(X, y)
        if not use_oof_te or len(X) < max(2, self.oof_splits):
            return self.transform(X)

        y_arr = np.asarray(y, dtype=np.float64)
        feats, p_lat, p_lon, d_lat, d_lon, p_cluster, d_cluster, dist = self._build_base_features(X)

        # Compute OOF target-encoding and spatial KNN features
        kf = KFold(n_splits=self.oof_splits, shuffle=True, random_state=self.seed)
        te_keys: list[str] | None = None
        oof_arrays: dict[str, np.ndarray] = {}

        for tr_idx, va_idx in kf.split(X):
            fold_state = self._fit_target_state(
                X.iloc[tr_idx],
                y_arr[tr_idx],
                p_lat[tr_idx],
                p_lon[tr_idx],
                d_lat[tr_idx],
                d_lon[tr_idx],
                p_cluster[tr_idx],
                d_cluster[tr_idx],
            )
            fold_te = self._apply_target_state(
                X.iloc[va_idx],
                fold_state,
                p_lat[va_idx],
                p_lon[va_idx],
                d_lat[va_idx],
                d_lon[va_idx],
                p_cluster[va_idx],
                d_cluster[va_idx],
                dist[va_idx],
            )
            if te_keys is None:
                te_keys = list(fold_te.keys())
                oof_arrays = {k: np.empty(len(X), dtype=np.float64) for k in te_keys}
            for k in te_keys:
                oof_arrays[k][va_idx] = fold_te[k]

        feats.update(oof_arrays)
        out = pd.DataFrame(feats, index=X.index, dtype=np.float64)
        out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out[self.feature_columns_]

    def get_feature_names_out(self) -> list[str]:
        """Return ordered output column names after fitting."""
        self._check_fitted()
        return list(self.feature_columns_)
