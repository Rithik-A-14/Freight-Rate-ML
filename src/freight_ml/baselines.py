from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from freight_ml.config import ROOT_DIR, SEED, TARGET_COL
from freight_ml.data import attach_city_coords, build_city_coord_lookup, load_raw_data
from freight_ml.metrics import regression_metrics, slice_diagnostics
from freight_ml.splits import (
    PREDS_DIR,
    assert_no_temporal_leakage,
    make_expanding_cv_splits,
    make_holdout_split,
    save_prediction_bundle,
)

EXPERIMENTS_MD = ROOT_DIR / "docs" / "EXPERIMENTS.md"
MLRUNS_DIR = ROOT_DIR / "mlruns"
MLRUNS_URI = f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}"
EXPERIMENT_NAME = "freight_rate_ml"
MIN_RATE = 1.0


@dataclass
class HierarchicalStatBaseline:
    """Hierarchical baseline: (pickup, delivery, equipment) -> lane -> equipment -> global."""

    agg: str = "median"
    use_rpm: bool = False
    global_stat_: float = 0.0
    equip_stat_: dict[str, float] | None = None
    lane_stat_: dict[str, float] | None = None
    lane_equip_stat_: dict[str, float] | None = None

    def _agg_series(self, s: pd.Series) -> float:
        return float(s.median() if self.agg == "median" else s.mean())

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> HierarchicalStatBaseline:
        target = np.asarray(y, dtype=np.float64)
        if self.use_rpm:
            dist = np.maximum(df["distance"].to_numpy(dtype=np.float64), 1.0)
            target = target / dist

        tmp = pd.DataFrame(
            {
                "lane": df["pickup"].astype(str) + "->" + df["delivery"].astype(str),
                "equipment": df["equipment"].astype(str),
                "target": target,
            }
        )
        tmp["lane_equip"] = tmp["lane"] + "|" + tmp["equipment"]

        self.global_stat_ = self._agg_series(tmp["target"])
        agg_fn = "median" if self.agg == "median" else "mean"
        self.equip_stat_ = tmp.groupby("equipment")["target"].agg(agg_fn).to_dict()
        self.lane_stat_ = tmp.groupby("lane")["target"].agg(agg_fn).to_dict()
        self.lane_equip_stat_ = tmp.groupby("lane_equip")["target"].agg(agg_fn).to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        lane = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)
        equip = df["equipment"].astype(str)
        lane_equip = lane + "|" + equip

        pred = lane_equip.map(self.lane_equip_stat_)
        pred = pred.fillna(lane.map(self.lane_stat_))
        pred = pred.fillna(equip.map(self.equip_stat_))
        pred = pred.fillna(self.global_stat_).to_numpy(dtype=np.float64)

        if self.use_rpm:
            dist = np.maximum(df["distance"].to_numpy(dtype=np.float64), 1.0)
            pred = pred * dist

        return np.clip(pred, MIN_RATE, None)


def _prepare_ridge_frame(
    df: pd.DataFrame,
    mode: str,
    coord_lookup: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = df.copy()
    if mode == "reduced" and coord_lookup is not None:
        out = attach_city_coords(out, coord_lookup)

    dates = pd.to_datetime(out["date"], errors="raise")
    out["abs_weight"] = out["weight"].abs()
    out["dow"] = dates.dt.dayofweek.astype(np.float64)
    out["month"] = dates.dt.month.astype(np.float64)
    out["is_weekend"] = (dates.dt.dayofweek >= 5).astype(np.float64)
    return out


class RidgeBaseline:
    """Linear Ridge baseline trained on log1p(posted_rate) with strict in-fold preprocessing."""

    def __init__(self, mode: str = "full", alpha: float = 10.0, seed: int = SEED) -> None:
        self.mode = mode
        self.alpha = alpha
        self.seed = seed
        self.coord_lookup_: pd.DataFrame | None = None
        self.pipeline_: Pipeline | None = None

    def _num_cols(self) -> list[str]:
        base = [
            "distance",
            "abs_weight",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "dow",
            "month",
            "is_weekend",
        ]
        if self.mode == "full":
            return base + ["market_index", "quote_signal"]
        return base

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> RidgeBaseline:
        if self.mode == "reduced":
            self.coord_lookup_ = build_city_coord_lookup(df)
        x_tr = _prepare_ridge_frame(df, self.mode, self.coord_lookup_)
        num_cols = self._num_cols()
        cat_cols = ["pickup", "delivery", "equipment"]

        pre = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
        self.pipeline_ = Pipeline(
            [
                ("pre", pre),
                ("model", Ridge(alpha=self.alpha, random_state=self.seed)),
            ]
        )
        y_log = np.log1p(np.clip(np.asarray(y, dtype=np.float64), 0.0, None))
        self.pipeline_.fit(x_tr[num_cols + cat_cols], y_log)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipeline_ is not None
        x_ev = _prepare_ridge_frame(df, self.mode, self.coord_lookup_)
        num_cols = self._num_cols()
        cat_cols = ["pickup", "delivery", "equipment"]
        pred_log = self.pipeline_.predict(x_ev[num_cols + cat_cols])
        return np.clip(np.expm1(np.clip(pred_log, -5.0, 15.0)), MIN_RATE, None)


def _append_experiments_ledger(rows: list[dict[str, Any]]) -> None:
    if not EXPERIMENTS_MD.exists():
        return
    text = EXPERIMENTS_MD.read_text()
    lines = [
        line
        for line in text.splitlines()
        if "pending Feature 2 baselines" not in line
    ]
    existing_runs = {line.split("|")[1].strip() for line in lines if line.startswith("| ")}
    for r in rows:
        if r["run_name"] in existing_runs:
            continue
        lines.append(
            f"| {r['run_name']} | {r['feature_mode']} | {r['model_family']} | {SEED} | "
            f"{r['target']} | {r['holdout_rmse']:.2f} | {r['holdout_mae']:.2f} | "
            f"{r['holdout_mape']:.2f} | {r['holdout_r2']:.4f} | {r['cv_mean_rmse']:.2f} | "
            f"`{r['mlflow_run_id'][:8]}` | {r['notes']} |"
        )
    EXPERIMENTS_MD.write_text("\n".join(lines) + "\n")


def run_baselines() -> dict[str, Any]:
    """Run all baseline models on temporal CV + 2-month holdout, log to MLflow, save preds."""
    train, val, dec = load_raw_data()
    y_all = train[TARGET_COL].to_numpy(dtype=np.float64)

    holdout_fold = make_holdout_split(train)
    cv_folds = make_expanding_cv_splits(train)
    assert_no_temporal_leakage(train, [holdout_fold, *cv_folds])

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    specs: list[dict[str, Any]] = [
        {
            "run_name": "baseline_lane_median",
            "model_family": "Hierarchical Median",
            "feature_mode": "reduced",
            "target": "posted_rate",
            "builder": lambda: HierarchicalStatBaseline(agg="median", use_rpm=False),
            "dec_safe": True,
            "notes": "lane+eq -> lane -> eq -> global median",
        },
        {
            "run_name": "baseline_lane_mean",
            "model_family": "Hierarchical Mean",
            "feature_mode": "reduced",
            "target": "posted_rate",
            "builder": lambda: HierarchicalStatBaseline(agg="mean", use_rpm=False),
            "dec_safe": True,
            "notes": "lane+eq -> lane -> eq -> global mean",
        },
        {
            "run_name": "baseline_rate_per_mile",
            "model_family": "Hierarchical RPM Median",
            "feature_mode": "reduced",
            "target": "rate_per_mile",
            "builder": lambda: HierarchicalStatBaseline(agg="median", use_rpm=True),
            "dec_safe": True,
            "notes": "median(rate/dist) * dist fallback",
        },
        {
            "run_name": "baseline_ridge_reduced",
            "model_family": "Ridge (alpha=10)",
            "feature_mode": "reduced",
            "target": "log1p(posted_rate)",
            "builder": lambda: RidgeBaseline(mode="reduced", alpha=10.0, seed=SEED),
            "dec_safe": True,
            "notes": "OHE + scaled reduced features + city coords",
        },
        {
            "run_name": "baseline_ridge_full",
            "model_family": "Ridge (alpha=10)",
            "feature_mode": "full",
            "target": "log1p(posted_rate)",
            "builder": lambda: RidgeBaseline(mode="full", alpha=10.0, seed=SEED),
            "dec_safe": False,
            "notes": "full features; dec preds from reduced Ridge",
        },
    ]

    summary: dict[str, Any] = {}
    ledger_rows: list[dict[str, Any]] = []
    reduced_dec_pred: np.ndarray | None = None

    for spec in specs:
        run_name = spec["run_name"]
        cv_idx_parts: list[np.ndarray] = []
        cv_pred_parts: list[np.ndarray] = []
        fold_metrics: list[dict[str, float | str]] = []

        for fold in cv_folds:
            model = spec["builder"]()
            model.fit(train.iloc[fold.train_idx], y_all[fold.train_idx])
            pred = model.predict(train.iloc[fold.val_idx])
            m = regression_metrics(y_all[fold.val_idx], pred)
            fold_metrics.append({"fold": fold.name, **m})
            cv_idx_parts.append(fold.val_idx)
            cv_pred_parts.append(pred)

        cv_idx = np.concatenate(cv_idx_parts)
        cv_pred = np.concatenate(cv_pred_parts)
        order = np.argsort(cv_idx)
        cv_idx = cv_idx[order]
        cv_pred = cv_pred[order]

        cv_mean_rmse = float(np.mean([f["rmse"] for f in fold_metrics]))
        cv_std_rmse = float(np.std([f["rmse"] for f in fold_metrics]))
        cv_mean_mae = float(np.mean([f["mae"] for f in fold_metrics]))
        cv_mean_mape = float(np.mean([f["mape"] for f in fold_metrics]))
        cv_mean_r2 = float(np.mean([f["r2"] for f in fold_metrics]))

        # Primary 2-month holdout (2025-09..2025-10)
        holdout_model = spec["builder"]()
        holdout_train = train.iloc[holdout_fold.train_idx]
        holdout_val = train.iloc[holdout_fold.val_idx]
        holdout_model.fit(holdout_train, y_all[holdout_fold.train_idx])
        holdout_pred = holdout_model.predict(holdout_val)
        hm = regression_metrics(y_all[holdout_fold.val_idx], holdout_pred)
        holdout_slices = slice_diagnostics(
            holdout_val, y_all[holdout_fold.val_idx], holdout_pred, train_df=holdout_train
        )

        # Full-train fit for validation.csv & december-chart-inputs.csv
        full_model = spec["builder"]()
        full_model.fit(train, y_all)
        val_pred = full_model.predict(val)
        if spec["dec_safe"]:
            dec_pred = full_model.predict(dec)
            if run_name == "baseline_ridge_reduced":
                reduced_dec_pred = dec_pred
        else:
            assert reduced_dec_pred is not None
            dec_pred = reduced_dec_pred

        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "model_family": spec["model_family"],
                    "feature_mode": spec["feature_mode"],
                    "target": spec["target"],
                    "seed": SEED,
                }
            )
            mlflow.log_metrics(
                {
                    "holdout_rmse": hm["rmse"],
                    "holdout_mae": hm["mae"],
                    "holdout_mape": hm["mape"],
                    "holdout_r2": hm["r2"],
                    "cv_mean_rmse": cv_mean_rmse,
                    "cv_std_rmse": cv_std_rmse,
                    "cv_mean_mae": cv_mean_mae,
                    "cv_mean_mape": cv_mean_mape,
                    "cv_mean_r2": cv_mean_r2,
                }
            )

        bundle_path = PREDS_DIR / f"{run_name}.npz"
        save_prediction_bundle(
            bundle_path,
            cv_idx=cv_idx,
            cv_pred=cv_pred,
            holdout_idx=holdout_fold.val_idx,
            holdout_pred=holdout_pred,
            val_load_id=val["load_id"].to_numpy(),
            val_pred=val_pred,
            dec_date=dec["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            dec_pred=dec_pred,
            model_name=run_name,
            feature_mode=spec["feature_mode"],
            mlflow_run_id=run_id,
        )

        record = {
            "run_name": run_name,
            "model_family": spec["model_family"],
            "feature_mode": spec["feature_mode"],
            "target": spec["target"],
            "holdout_rmse": round(hm["rmse"], 4),
            "holdout_mae": round(hm["mae"], 4),
            "holdout_mape": round(hm["mape"], 4),
            "holdout_r2": round(hm["r2"], 6),
            "cv_mean_rmse": round(cv_mean_rmse, 4),
            "cv_std_rmse": round(cv_std_rmse, 4),
            "cv_mean_mae": round(cv_mean_mae, 4),
            "cv_mean_mape": round(cv_mean_mape, 4),
            "cv_mean_r2": round(cv_mean_r2, 6),
            "folds": fold_metrics,
            "mlflow_run_id": run_id,
            "pred_bundle": str(bundle_path.relative_to(ROOT_DIR)),
            "notes": spec["notes"],
            "holdout_unseen_lane_rmse": float(
                holdout_slices.loc[
                    holdout_slices["slice_value"] == "unseen_lane", "rmse"
                ].iloc[0]
            )
            if (holdout_slices["slice_value"] == "unseen_lane").any()
            else None,
        }
        summary[run_name] = record
        ledger_rows.append(record)

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = PREDS_DIR / "baselines_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    _append_experiments_ledger(ledger_rows)
    return summary


if __name__ == "__main__":
    results = run_baselines()
    for name, rec in results.items():
        print(
            f"{name:24s} | holdout RMSE={rec['holdout_rmse']:8.2f} "
            f"MAE={rec['holdout_mae']:7.2f} MAPE={rec['holdout_mape']:6.2f}% "
            f"R2={rec['holdout_r2']:.4f} | CV RMSE={rec['cv_mean_rmse']:8.2f} "
            f"| run={rec['mlflow_run_id'][:8]}"
        )
