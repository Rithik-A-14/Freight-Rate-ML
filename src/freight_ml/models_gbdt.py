"""Classical, linear, and tuned GBDT models for freight rate prediction.

Trains and logs to local MLflow (experiment ``freight_rate_ml``):
- ``ridge_spline``: StandardScaler + SplineTransformer + Ridge comparator
- ``huber_linear``: StandardScaler + HuberRegressor comparator
- ``histgb``: scikit-learn HistGradientBoostingRegressor
- ``lightgbm``: Optuna-tuned LightGBM (time-aware expanding CV objective)
- ``xgboost``: Optuna-tuned XGBoost (``tree_method="hist"``, ``device="cuda"``)
- ``catboost``: Optuna-tuned CatBoost with native categoricals + engineered features
- ``best_reduced``: Best GBDT family retrained on ``mode="reduced"`` for
  ``december-chart-inputs.csv``

All feature transformations and target encodings are fit strictly inside each
training fold via ``FeaturePipeline``. ``use_quote_signal`` stays ``False`` due
to the documented monthly regime-flip drift between train and validation.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import catboost as cb
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from freight_ml.config import ROOT_DIR, SEED, TARGET_COL
from freight_ml.data import attach_city_coords, build_city_coord_lookup, load_raw_data
from freight_ml.features import FeaturePipeline
from freight_ml.metrics import regression_metrics, slice_diagnostics
from freight_ml.splits import (
    PREDS_DIR,
    TemporalFold,
    assert_no_temporal_leakage,
    make_expanding_cv_splits,
    make_holdout_split,
    save_prediction_bundle,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("mlflow").setLevel(logging.WARNING)

MLRUNS_DIR = ROOT_DIR / "mlruns"
MLRUNS_URI = f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}"
EXPERIMENT_NAME = "freight_rate_ml"
SUMMARY_PATH = PREDS_DIR / "gbdt_summary.json"
MIN_RATE = 1.0

TargetMode = Literal["raw", "log1p", "rpm"]
LossMode = Literal["l2", "l1", "huber"]

CAT_COLS = ["pickup", "delivery", "equipment"]
SPLINE_COLS = ["distance", "weight_clean", "haversine_miles", "day_of_year"]


def transform_target(y: np.ndarray, distance: np.ndarray, mode: TargetMode) -> np.ndarray:
    """Transform posted_rate into the training target space."""
    y_arr = np.asarray(y, dtype=np.float64)
    if mode == "raw":
        return y_arr
    if mode == "log1p":
        return np.log1p(np.maximum(y_arr, 0.0))
    if mode == "rpm":
        dist = np.maximum(np.asarray(distance, dtype=np.float64), 1.0)
        return y_arr / dist
    raise ValueError(f"Unknown target mode: {mode}")


def inverse_transform_target(
    y_hat: np.ndarray,
    distance: np.ndarray,
    mode: TargetMode,
    min_rate: float = MIN_RATE,
) -> np.ndarray:
    """Map model predictions back to positive dollar posted_rate."""
    pred = np.asarray(y_hat, dtype=np.float64)
    if mode == "raw":
        out = pred
    elif mode == "log1p":
        out = np.expm1(np.clip(pred, -10.0, 12.0))
    elif mode == "rpm":
        dist = np.maximum(np.asarray(distance, dtype=np.float64), 1.0)
        out = pred * dist
    else:
        raise ValueError(f"Unknown target mode: {mode}")
    return np.clip(out, min_rate, None)


def _prepare_dec_for_full_mode(dec_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Attach train-derived city coordinates and NaN market cols so full pipeline runs cleanly."""
    lookup = build_city_coord_lookup(train_df)
    out = attach_city_coords(dec_df, lookup)
    if "market_index" not in out.columns:
        out["market_index"] = np.nan
    if "quote_signal" not in out.columns:
        out["quote_signal"] = np.nan
    return out


def _extract_cats(df: pd.DataFrame) -> pd.DataFrame:
    """Extract string categorical columns for native CatBoost handling."""
    out = pd.DataFrame(index=df.index)
    for col in CAT_COLS:
        out[col] = df[col].fillna("__MISSING__").astype(str)
    return out


@dataclass
class PreparedFold:
    """Cached leak-free feature matrices for a single temporal split."""

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    X_tr: np.ndarray
    X_va: np.ndarray
    cat_tr: pd.DataFrame
    cat_va: pd.DataFrame
    y_tr: np.ndarray
    y_va: np.ndarray
    dist_tr: np.ndarray
    dist_va: np.ndarray
    feature_names: list[str]


def prepare_folds(
    train_df: pd.DataFrame,
    y: np.ndarray,
    folds: list[TemporalFold],
    mode: str = "full",
    use_quote_signal: bool = False,
    seed: int = SEED,
) -> list[PreparedFold]:
    """Fit FeaturePipeline strictly inside each training fold and cache float32 arrays."""
    prepared: list[PreparedFold] = []
    for fold in folds:
        tr_df = train_df.iloc[fold.train_idx]
        va_df = train_df.iloc[fold.val_idx]
        y_tr = np.asarray(y[fold.train_idx], dtype=np.float64)
        y_va = np.asarray(y[fold.val_idx], dtype=np.float64)

        pipe = FeaturePipeline(
            mode=mode,
            use_market_index=(mode == "full"),
            use_quote_signal=use_quote_signal,
            seed=seed,
        )
        X_tr_df = pipe.fit_transform(tr_df, y_tr, use_oof_te=True)
        X_va_df = pipe.transform(va_df)
        names = list(X_tr_df.columns)

        prepared.append(
            PreparedFold(
                name=fold.name,
                train_idx=fold.train_idx,
                val_idx=fold.val_idx,
                X_tr=X_tr_df.to_numpy(dtype=np.float32, copy=True),
                X_va=X_va_df.to_numpy(dtype=np.float32, copy=True),
                cat_tr=_extract_cats(tr_df).reset_index(drop=True),
                cat_va=_extract_cats(va_df).reset_index(drop=True),
                y_tr=y_tr,
                y_va=y_va,
                dist_tr=tr_df["distance"].to_numpy(dtype=np.float64),
                dist_va=va_df["distance"].to_numpy(dtype=np.float64),
                feature_names=names,
            )
        )
    return prepared


def prepare_inference_data(
    train_df: pd.DataFrame,
    y: np.ndarray,
    val_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    mode: str = "full",
    use_quote_signal: bool = False,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit FeaturePipeline on full training data and transform validation + December frames."""
    pipe = FeaturePipeline(
        mode=mode,
        use_market_index=(mode == "full"),
        use_quote_signal=use_quote_signal,
        seed=seed,
    )
    X_full_df = pipe.fit_transform(train_df, y, use_oof_te=True)
    X_val_df = pipe.transform(val_df)
    dec_in = dec_df if mode == "reduced" else _prepare_dec_for_full_mode(dec_df, train_df)
    X_dec_df = pipe.transform(dec_in)

    return {
        "X_full": X_full_df.to_numpy(dtype=np.float32, copy=True),
        "X_val": X_val_df.to_numpy(dtype=np.float32, copy=True),
        "X_dec": X_dec_df.to_numpy(dtype=np.float32, copy=True),
        "cat_full": _extract_cats(train_df).reset_index(drop=True),
        "cat_val": _extract_cats(val_df).reset_index(drop=True),
        "cat_dec": _extract_cats(dec_df).reset_index(drop=True),
        "y_full": np.asarray(y, dtype=np.float64),
        "dist_full": train_df["distance"].to_numpy(dtype=np.float64),
        "dist_val": val_df["distance"].to_numpy(dtype=np.float64),
        "dist_dec": dec_df["distance"].to_numpy(dtype=np.float64),
        "feature_names": list(X_full_df.columns),
    }


def _build_catboost_frame(
    X: np.ndarray, cats: pd.DataFrame, feature_names: list[str]
) -> pd.DataFrame:
    """Combine numeric engineered features with raw string categorical columns."""
    num_df = pd.DataFrame(X, columns=feature_names)
    return pd.concat([num_df, cats.reset_index(drop=True)], axis=1)


def _fit_predict_linear(
    model_kind: Literal["ridge_spline", "huber_linear"],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    dist_tr: np.ndarray,
    dist_va: np.ndarray,
    feature_names: list[str],
    target_mode: TargetMode = "log1p",
    alpha: float = 10.0,
) -> np.ndarray:
    spline_indices = [feature_names.index(c) for c in SPLINE_COLS if c in feature_names]
    other_indices = [i for i in range(len(feature_names)) if i not in spline_indices]

    if model_kind == "ridge_spline":
        pre = ColumnTransformer(
            transformers=[
                (
                    "spline",
                    Pipeline(
                        [
                            ("scale", StandardScaler()),
                            (
                                "spline",
                                SplineTransformer(n_knots=6, degree=3, extrapolation="linear"),
                            ),
                        ]
                    ),
                    spline_indices,
                ),
                ("num", StandardScaler(), other_indices),
            ]
        )
        reg = Ridge(alpha=alpha)
    else:
        pre = StandardScaler()
        reg = HuberRegressor(alpha=alpha, max_iter=300, epsilon=1.35)

    pipe = Pipeline([("pre", pre), ("reg", reg)])
    yt = transform_target(y_tr, dist_tr, target_mode)
    pipe.fit(X_tr, yt)
    pred_t = pipe.predict(X_va)
    return inverse_transform_target(pred_t, dist_va, target_mode)


def _fit_predict_histgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    dist_tr: np.ndarray,
    dist_va: np.ndarray,
    target_mode: TargetMode = "rpm",
    loss: LossMode = "l2",
    params: dict[str, Any] | None = None,
    seed: int = SEED,
) -> np.ndarray:
    loss_map = {"l2": "squared_error", "l1": "absolute_error", "huber": "squared_error"}
    hp = params or {}
    model = HistGradientBoostingRegressor(
        loss=loss_map[loss],
        learning_rate=hp.get("learning_rate", 0.05),
        max_iter=hp.get("max_iter", 400),
        max_leaf_nodes=hp.get("max_leaf_nodes", 63),
        min_samples_leaf=hp.get("min_samples_leaf", 30),
        l2_regularization=hp.get("l2_regularization", 1.0),
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=seed,
    )
    yt = transform_target(y_tr, dist_tr, target_mode)
    model.fit(X_tr, yt)
    pred_t = model.predict(X_va)
    return inverse_transform_target(pred_t, dist_va, target_mode)


def _lgb_objective(loss: LossMode) -> str:
    return {"l2": "regression", "l1": "regression_l1", "huber": "huber"}[loss]


def _fit_predict_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    dist_tr: np.ndarray,
    dist_va: np.ndarray,
    target_mode: TargetMode = "rpm",
    loss: LossMode = "l2",
    params: dict[str, Any] | None = None,
    y_va: np.ndarray | None = None,
    seed: int = SEED,
) -> np.ndarray:
    hp = params or {}
    model_kwargs: dict[str, Any] = {
        "objective": _lgb_objective(loss),
        "n_estimators": hp.get("n_estimators", 1200),
        "learning_rate": hp.get("learning_rate", 0.04),
        "num_leaves": hp.get("num_leaves", 63),
        "min_child_samples": hp.get("min_child_samples", 30),
        "subsample": hp.get("subsample", 0.8),
        "subsample_freq": 1,
        "colsample_bytree": hp.get("colsample_bytree", 0.8),
        "reg_alpha": hp.get("reg_alpha", 0.1),
        "reg_lambda": hp.get("reg_lambda", 1.0),
        "n_jobs": 4,
        "random_state": seed,
        "verbose": -1,
    }
    if loss == "huber":
        model_kwargs["alpha"] = hp.get("huber_alpha", 1.0)
    model = lgb.LGBMRegressor(**model_kwargs)
    yt_tr = transform_target(y_tr, dist_tr, target_mode)
    if y_va is not None:
        yt_va = transform_target(y_va, dist_va, target_mode)
        model.fit(
            X_tr,
            yt_tr,
            eval_set=[(X_va, yt_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        model.fit(X_tr, yt_tr)
    pred_t = model.predict(X_va)
    return inverse_transform_target(pred_t, dist_va, target_mode)


def _xgb_objective(loss: LossMode) -> str:
    return {"l2": "reg:squarederror", "l1": "reg:absoluteerror", "huber": "reg:pseudohubererror"}[
        loss
    ]


def _fit_predict_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    dist_tr: np.ndarray,
    dist_va: np.ndarray,
    target_mode: TargetMode = "rpm",
    loss: LossMode = "l2",
    params: dict[str, Any] | None = None,
    y_va: np.ndarray | None = None,
    device: str = "cuda",
    seed: int = SEED,
) -> np.ndarray:
    hp = params or {}
    model_kwargs: dict[str, Any] = {
        "objective": _xgb_objective(loss),
        "tree_method": "hist",
        "device": device,
        "n_estimators": hp.get("n_estimators", 1200),
        "learning_rate": hp.get("learning_rate", 0.04),
        "max_depth": hp.get("max_depth", 6),
        "min_child_weight": hp.get("min_child_weight", 10.0),
        "subsample": hp.get("subsample", 0.8),
        "colsample_bytree": hp.get("colsample_bytree", 0.8),
        "reg_alpha": hp.get("reg_alpha", 0.1),
        "reg_lambda": hp.get("reg_lambda", 1.0),
        "random_state": seed,
        "verbosity": 0,
    }
    if y_va is not None:
        model_kwargs["early_stopping_rounds"] = 50
    model = xgb.XGBRegressor(**model_kwargs)
    yt_tr = transform_target(y_tr, dist_tr, target_mode)
    if y_va is not None:
        yt_va = transform_target(y_va, dist_va, target_mode)
        model.fit(X_tr, yt_tr, eval_set=[(X_va, yt_va)], verbose=False)
    else:
        model.fit(X_tr, yt_tr, verbose=False)
    pred_t = model.predict(X_va)
    return inverse_transform_target(pred_t, dist_va, target_mode)


def _cb_loss(loss: LossMode) -> str:
    return {"l2": "RMSE", "l1": "MAE", "huber": "Huber:delta=1.0"}[loss]


def _fit_predict_catboost(
    X_tr: np.ndarray,
    cat_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    cat_va: pd.DataFrame,
    dist_tr: np.ndarray,
    dist_va: np.ndarray,
    feature_names: list[str],
    target_mode: TargetMode = "rpm",
    loss: LossMode = "l2",
    params: dict[str, Any] | None = None,
    y_va: np.ndarray | None = None,
    seed: int = SEED,
) -> np.ndarray:
    hp = params or {}
    df_tr = _build_catboost_frame(X_tr, cat_tr, feature_names)
    df_va = _build_catboost_frame(X_va, cat_va, feature_names)
    cat_idx = list(range(len(feature_names), len(feature_names) + len(CAT_COLS)))

    model = cb.CatBoostRegressor(
        loss_function=_cb_loss(loss),
        iterations=hp.get("iterations", 900),
        learning_rate=hp.get("learning_rate", 0.06),
        depth=hp.get("depth", 6),
        l2_leaf_reg=hp.get("l2_leaf_reg", 3.0),
        random_strength=hp.get("random_strength", 1.0),
        bagging_temperature=hp.get("bagging_temperature", 0.5),
        max_ctr_complexity=2,
        one_hot_max_size=10,
        rsm=0.8,
        random_seed=seed,
        thread_count=8,
        verbose=False,
    )
    yt_tr = transform_target(y_tr, dist_tr, target_mode)
    if y_va is not None:
        yt_va = transform_target(y_va, dist_va, target_mode)
        model.fit(
            df_tr,
            yt_tr,
            cat_features=cat_idx,
            eval_set=(df_va, yt_va),
            early_stopping_rounds=60,
            verbose=False,
        )
    else:
        model.fit(df_tr, yt_tr, cat_features=cat_idx, verbose=False)
    pred_t = model.predict(df_va)
    return inverse_transform_target(pred_t, dist_va, target_mode)


def run_target_loss_ablation(
    cv_folds: list[PreparedFold],
    holdout_fold: PreparedFold,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Compare target transforms (raw, log1p, rpm) x losses (l2, l1, huber) with LightGBM."""
    results: list[dict[str, Any]] = []
    # Use last 3 CV folds for fast ablation signal while keeping temporal rigor
    ablation_folds = cv_folds[-3:]
    for target_mode in ("raw", "log1p", "rpm"):
        for loss in ("l2", "l1", "huber"):
            if target_mode == "raw" and loss == "huber":
                hp = {
                    "n_estimators": 500,
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                    "huber_alpha": 200.0,
                }
            elif target_mode == "log1p" and loss == "huber":
                hp = {
                    "n_estimators": 500,
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                    "huber_alpha": 0.25,
                }
            else:
                hp = {
                    "n_estimators": 500,
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                    "huber_alpha": 0.5,
                }

            fold_rmses = []
            for f in ablation_folds:
                p = _fit_predict_lgb(
                    f.X_tr,
                    f.y_tr,
                    f.X_va,
                    f.dist_tr,
                    f.dist_va,
                    target_mode=target_mode,
                    loss=loss,
                    params=hp,
                    y_va=f.y_va,
                    seed=seed,
                )
                fold_rmses.append(regression_metrics(f.y_va, p)["rmse"])

            hp_pred = _fit_predict_lgb(
                holdout_fold.X_tr,
                holdout_fold.y_tr,
                holdout_fold.X_va,
                holdout_fold.dist_tr,
                holdout_fold.dist_va,
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=holdout_fold.y_va,
                seed=seed,
            )
            hm = regression_metrics(holdout_fold.y_va, hp_pred)
            results.append(
                {
                    "target_mode": target_mode,
                    "loss": loss,
                    "cv3_mean_rmse": round(float(np.mean(fold_rmses)), 4),
                    "holdout_rmse": round(hm["rmse"], 4),
                    "holdout_mae": round(hm["mae"], 4),
                    "holdout_mape": round(hm["mape"], 4),
                    "holdout_r2": round(hm["r2"], 4),
                }
            )
    results.sort(key=lambda r: r["cv3_mean_rmse"])
    return results


def tune_lightgbm(
    cv_folds: list[PreparedFold],
    target_mode: TargetMode,
    loss: LossMode,
    n_trials: int = 15,
    seed: int = SEED,
) -> tuple[dict[str, Any], float]:
    """Tune LightGBM hyperparameters with Optuna on expanding-window temporal CV RMSE."""
    tune_folds = cv_folds[-3:] if n_trials >= 8 else cv_folds[-2:]

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "n_estimators": 1400,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        if loss == "huber":
            params["huber_alpha"] = trial.suggest_float("huber_alpha", 0.1, 2.0, log=True)
        rmses = []
        for f in tune_folds:
            pred = _fit_predict_lgb(
                f.X_tr,
                f.y_tr,
                f.X_va,
                f.dist_tr,
                f.dist_va,
                target_mode=target_mode,
                loss=loss,
                params=params,
                y_va=f.y_va,
                seed=seed,
            )
            rmses.append(regression_metrics(f.y_va, pred)["rmse"])
        return float(np.mean(rmses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["n_estimators"] = 1400
    return best, float(study.best_value)


def tune_xgboost(
    cv_folds: list[PreparedFold],
    target_mode: TargetMode,
    loss: LossMode,
    n_trials: int = 12,
    device: str = "cuda",
    seed: int = SEED,
) -> tuple[dict[str, Any], float]:
    """Tune XGBoost hyperparameters with Optuna (hist + CUDA) on temporal CV RMSE."""
    tune_folds = cv_folds[-3:] if n_trials >= 8 else cv_folds[-2:]

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "n_estimators": 1400,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 40.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        rmses = []
        for f in tune_folds:
            pred = _fit_predict_xgb(
                f.X_tr,
                f.y_tr,
                f.X_va,
                f.dist_tr,
                f.dist_va,
                target_mode=target_mode,
                loss=loss,
                params=params,
                y_va=f.y_va,
                device=device,
                seed=seed,
            )
            rmses.append(regression_metrics(f.y_va, pred)["rmse"])
        return float(np.mean(rmses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["n_estimators"] = 1400
    return best, float(study.best_value)


def tune_catboost(
    cv_folds: list[PreparedFold],
    target_mode: TargetMode,
    loss: LossMode,
    n_trials: int = 8,
    seed: int = SEED,
) -> tuple[dict[str, Any], float]:
    """Tune CatBoost (native categoricals) with Optuna on temporal CV RMSE."""
    tune_folds = cv_folds[-2:]

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "iterations": 1200,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.09, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.2, 3.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }
        rmses = []
        for f in tune_folds:
            pred = _fit_predict_catboost(
                f.X_tr,
                f.cat_tr,
                f.y_tr,
                f.X_va,
                f.cat_va,
                f.dist_tr,
                f.dist_va,
                f.feature_names,
                target_mode=target_mode,
                loss=loss,
                params=params,
                y_va=f.y_va,
                seed=seed,
            )
            rmses.append(regression_metrics(f.y_va, pred)["rmse"])
        return float(np.mean(rmses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["iterations"] = 900
    return best, float(study.best_value)


def _evaluate_and_log_model(
    model_name: str,
    fit_predict_cv: Any,
    fit_predict_inf: Any,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    cv_folds: list[PreparedFold],
    holdout_fold: PreparedFold,
    inf_data: dict[str, Any],
    *,
    feature_mode: str,
    target_mode: TargetMode,
    loss: LossMode,
    params: dict[str, Any],
    notes: str = "",
) -> dict[str, Any]:
    """Run 5-fold CV, 2-month holdout, full->val/dec inference, log to MLflow, and save .npz."""
    cv_idx_parts: list[np.ndarray] = []
    cv_pred_parts: list[np.ndarray] = []
    cv_fold_rmses: list[float] = []
    cv_fold_maes: list[float] = []

    for f in cv_folds:
        pred = fit_predict_cv(f)
        m = regression_metrics(f.y_va, pred)
        cv_idx_parts.append(f.val_idx)
        cv_pred_parts.append(pred)
        cv_fold_rmses.append(m["rmse"])
        cv_fold_maes.append(m["mae"])

    cv_idx = np.concatenate(cv_idx_parts)
    cv_pred = np.concatenate(cv_pred_parts)

    holdout_pred = fit_predict_cv(holdout_fold)
    holdout_metrics = regression_metrics(holdout_fold.y_va, holdout_pred)

    # Slice diagnostics on holdout (unseen cities / equipment)
    holdout_df_slice = train_df.iloc[holdout_fold.val_idx]
    holdout_train_slice = train_df.iloc[holdout_fold.train_idx]
    diag = slice_diagnostics(
        holdout_df_slice,
        holdout_fold.y_va,
        holdout_pred,
        train_df=holdout_train_slice,
        by=["lane_status", "equipment"],
    )
    diag_records = diag.to_dict(orient="records")

    val_pred, dec_pred = fit_predict_inf(inf_data)
    cv_mean_rmse = float(np.mean(cv_fold_rmses))
    cv_mean_mae = float(np.mean(cv_fold_maes))

    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "model_name": model_name,
                "feature_mode": feature_mode,
                "target_mode": target_mode,
                "loss": loss,
                "seed": SEED,
                **{f"hp_{k}": v for k, v in params.items()},
            }
        )
        mlflow.log_metrics(
            {
                "holdout_rmse": holdout_metrics["rmse"],
                "holdout_mae": holdout_metrics["mae"],
                "holdout_mape": holdout_metrics["mape"],
                "holdout_r2": holdout_metrics["r2"],
                "cv_mean_rmse": cv_mean_rmse,
                "cv_mean_mae": cv_mean_mae,
                "val_pred_mean": float(np.mean(val_pred)),
                "val_pred_median": float(np.median(val_pred)),
                "dec_pred_mean": float(np.mean(dec_pred)),
            }
        )
        bundle_path = PREDS_DIR / f"{model_name}.npz"
        save_prediction_bundle(
            bundle_path,
            cv_idx=cv_idx,
            cv_pred=cv_pred,
            holdout_idx=holdout_fold.val_idx,
            holdout_pred=holdout_pred,
            val_load_id=val_df["load_id"].to_numpy(),
            val_pred=val_pred,
            dec_date=dec_df["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            dec_pred=dec_pred,
            model_name=model_name,
            feature_mode=feature_mode,
            mlflow_run_id=run_id,
        )

    return {
        "model_name": model_name,
        "feature_mode": feature_mode,
        "target_mode": target_mode,
        "loss": loss,
        "params": params,
        "holdout": {k: round(float(v), 4) for k, v in holdout_metrics.items()},
        "cv_mean_rmse": round(cv_mean_rmse, 4),
        "cv_mean_mae": round(cv_mean_mae, 4),
        "cv_fold_rmses": [round(float(x), 4) for x in cv_fold_rmses],
        "val_pred_stats": {
            "min": round(float(np.min(val_pred)), 2),
            "median": round(float(np.median(val_pred)), 2),
            "mean": round(float(np.mean(val_pred)), 2),
            "max": round(float(np.max(val_pred)), 2),
        },
        "dec_pred_stats": {
            "min": round(float(np.min(dec_pred)), 2),
            "median": round(float(np.median(dec_pred)), 2),
            "mean": round(float(np.mean(dec_pred)), 2),
            "max": round(float(np.max(dec_pred)), 2),
        },
        "slice_diagnostics": diag_records,
        "mlflow_run_id": run_id,
        "bundle_path": str(bundle_path.relative_to(ROOT_DIR)),
        "notes": notes,
    }


def _make_full_inference_fn(
    family: str,
    target_mode: TargetMode,
    loss: LossMode,
    params: dict[str, Any],
    device: str = "cuda",
) -> Any:
    """Return a callable (inf_data) -> (val_pred, dec_pred) fit on full train data."""

    def _run(inf: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        X_full, y_full = inf["X_full"], inf["y_full"]
        dist_full = inf["dist_full"]
        if family == "ridge_spline":
            vp = _fit_predict_linear(
                "ridge_spline",
                X_full,
                y_full,
                inf["X_val"],
                dist_full,
                inf["dist_val"],
                inf["feature_names"],
                target_mode=target_mode,
                alpha=params.get("alpha", 10.0),
            )
            dp = _fit_predict_linear(
                "ridge_spline",
                X_full,
                y_full,
                inf["X_dec"],
                dist_full,
                inf["dist_dec"],
                inf["feature_names"],
                target_mode=target_mode,
                alpha=params.get("alpha", 10.0),
            )
            return vp, dp
        if family == "huber_linear":
            vp = _fit_predict_linear(
                "huber_linear",
                X_full,
                y_full,
                inf["X_val"],
                dist_full,
                inf["dist_val"],
                inf["feature_names"],
                target_mode=target_mode,
                alpha=params.get("alpha", 1.0),
            )
            dp = _fit_predict_linear(
                "huber_linear",
                X_full,
                y_full,
                inf["X_dec"],
                dist_full,
                inf["dist_dec"],
                inf["feature_names"],
                target_mode=target_mode,
                alpha=params.get("alpha", 1.0),
            )
            return vp, dp
        if family == "histgb":
            vp = _fit_predict_histgb(
                X_full,
                y_full,
                inf["X_val"],
                dist_full,
                inf["dist_val"],
                target_mode=target_mode,
                loss=loss,
                params=params,
                seed=SEED,
            )
            dp = _fit_predict_histgb(
                X_full,
                y_full,
                inf["X_dec"],
                dist_full,
                inf["dist_dec"],
                target_mode=target_mode,
                loss=loss,
                params=params,
                seed=SEED,
            )
            return vp, dp
        if family == "lightgbm":
            # Use conservative iteration count without validation peeking
            hp = {**params, "n_estimators": min(params.get("n_estimators", 800), 750)}
            vp = _fit_predict_lgb(
                X_full,
                y_full,
                inf["X_val"],
                dist_full,
                inf["dist_val"],
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=None,
                seed=SEED,
            )
            dp = _fit_predict_lgb(
                X_full,
                y_full,
                inf["X_dec"],
                dist_full,
                inf["dist_dec"],
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=None,
                seed=SEED,
            )
            return vp, dp
        if family == "xgboost":
            hp = {**params, "n_estimators": min(params.get("n_estimators", 800), 750)}
            vp = _fit_predict_xgb(
                X_full,
                y_full,
                inf["X_val"],
                dist_full,
                inf["dist_val"],
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=None,
                device=device,
                seed=SEED,
            )
            dp = _fit_predict_xgb(
                X_full,
                y_full,
                inf["X_dec"],
                dist_full,
                inf["dist_dec"],
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=None,
                device=device,
                seed=SEED,
            )
            return vp, dp
        if family == "catboost":
            hp = {**params, "iterations": min(params.get("iterations", 900), 800)}
            vp = _fit_predict_catboost(
                X_full,
                inf["cat_full"],
                y_full,
                inf["X_val"],
                inf["cat_val"],
                dist_full,
                inf["dist_val"],
                inf["feature_names"],
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=None,
                seed=SEED,
            )
            dp = _fit_predict_catboost(
                X_full,
                inf["cat_full"],
                y_full,
                inf["X_dec"],
                inf["cat_dec"],
                dist_full,
                inf["dist_dec"],
                inf["feature_names"],
                target_mode=target_mode,
                loss=loss,
                params=hp,
                y_va=None,
                seed=SEED,
            )
            return vp, dp
        raise ValueError(f"Unknown model family: {family}")

    return _run


def run_gbdt_suite(
    *,
    smoke: bool = False,
    device: str = "cuda",
    lgb_trials: int = 15,
    xgb_trials: int = 12,
    cb_trials: int = 8,
) -> dict[str, Any]:
    """Run full target/loss ablation, classical comparators, tuned GBDTs, and reduced model."""
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train_df, val_df, dec_df = load_raw_data()
    if smoke:
        # Stratified-ish temporal tail slice keeping dates intact for fast end-to-end check
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(train_df), size=6000, replace=False))
        train_df = train_df.iloc[idx].reset_index(drop=True)
        lgb_trials = 2
        xgb_trials = 2
        cb_trials = 2

    y = train_df[TARGET_COL].to_numpy(dtype=np.float64)
    cv_split_objs = make_expanding_cv_splits(train_df)
    holdout_split_obj = make_holdout_split(train_df)
    assert_no_temporal_leakage(train_df, cv_split_objs + [holdout_split_obj])

    print(f"[gbdt] Preparing FULL feature folds (rows={len(train_df)}, smoke={smoke})...")
    cv_folds_full = prepare_folds(train_df, y, cv_split_objs, mode="full", use_quote_signal=False)
    holdout_full = prepare_folds(
        train_df, y, [holdout_split_obj], mode="full", use_quote_signal=False
    )[0]
    inf_full = prepare_inference_data(
        train_df, y, val_df, dec_df, mode="full", use_quote_signal=False
    )

    print("[gbdt] Running target x loss ablation (raw/log1p/rpm x l2/l1/huber)...")
    ablation = run_target_loss_ablation(cv_folds_full, holdout_full, seed=SEED)
    best_cfg = ablation[0]
    best_target: TargetMode = best_cfg["target_mode"]
    best_loss: LossMode = best_cfg["loss"]
    print(
        f"[gbdt] Best target/loss from CV3 ablation: "
        f"target={best_target}, loss={best_loss}, cv3_rmse={best_cfg['cv3_mean_rmse']:.2f}"
    )

    models_summary: dict[str, Any] = {}

    # 1. Linear & HistGB comparators
    print("[gbdt] Training gbdt_ridge_spline...")
    models_summary["gbdt_ridge_spline"] = _evaluate_and_log_model(
        "gbdt_ridge_spline",
        lambda f: _fit_predict_linear(
            "ridge_spline",
            f.X_tr,
            f.y_tr,
            f.X_va,
            f.dist_tr,
            f.dist_va,
            f.feature_names,
            target_mode="log1p",
            alpha=10.0,
        ),
        _make_full_inference_fn("ridge_spline", "log1p", "l2", {"alpha": 10.0}),
        train_df,
        val_df,
        dec_df,
        cv_folds_full,
        holdout_full,
        inf_full,
        feature_mode="full",
        target_mode="log1p",
        loss="l2",
        params={"alpha": 10.0},
        notes="Ridge + SplineTransformer comparator on log1p(posted_rate)",
    )

    print("[gbdt] Training gbdt_huber_linear...")
    models_summary["gbdt_huber_linear"] = _evaluate_and_log_model(
        "gbdt_huber_linear",
        lambda f: _fit_predict_linear(
            "huber_linear",
            f.X_tr,
            f.y_tr,
            f.X_va,
            f.dist_tr,
            f.dist_va,
            f.feature_names,
            target_mode="log1p",
            alpha=1.0,
        ),
        _make_full_inference_fn("huber_linear", "log1p", "huber", {"alpha": 1.0}),
        train_df,
        val_df,
        dec_df,
        cv_folds_full,
        holdout_full,
        inf_full,
        feature_mode="full",
        target_mode="log1p",
        loss="huber",
        params={"alpha": 1.0},
        notes="HuberRegressor linear comparator on log1p(posted_rate)",
    )

    histgb_hp = {
        "learning_rate": 0.05,
        "max_iter": 400,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 30,
    }
    print("[gbdt] Training gbdt_histgb...")
    models_summary["gbdt_histgb"] = _evaluate_and_log_model(
        "gbdt_histgb",
        lambda f: _fit_predict_histgb(
            f.X_tr,
            f.y_tr,
            f.X_va,
            f.dist_tr,
            f.dist_va,
            target_mode=best_target,
            loss=best_loss,
            params=histgb_hp,
            seed=SEED,
        ),
        _make_full_inference_fn("histgb", best_target, best_loss, histgb_hp),
        train_df,
        val_df,
        dec_df,
        cv_folds_full,
        holdout_full,
        inf_full,
        feature_mode="full",
        target_mode=best_target,
        loss=best_loss,
        params=histgb_hp,
        notes="scikit-learn HistGradientBoostingRegressor",
    )

    # 2. Optuna-tuned LightGBM
    print(f"[gbdt] Tuning LightGBM ({lgb_trials} Optuna trials)...")
    lgb_hp, lgb_tune_score = tune_lightgbm(
        cv_folds_full, best_target, best_loss, n_trials=lgb_trials, seed=SEED
    )
    print(f"[gbdt] LightGBM tuned CV RMSE={lgb_tune_score:.2f}, params={lgb_hp}")
    models_summary["gbdt_lightgbm"] = _evaluate_and_log_model(
        "gbdt_lightgbm",
        lambda f: _fit_predict_lgb(
            f.X_tr,
            f.y_tr,
            f.X_va,
            f.dist_tr,
            f.dist_va,
            target_mode=best_target,
            loss=best_loss,
            params=lgb_hp,
            y_va=f.y_va,
            seed=SEED,
        ),
        _make_full_inference_fn("lightgbm", best_target, best_loss, lgb_hp),
        train_df,
        val_df,
        dec_df,
        cv_folds_full,
        holdout_full,
        inf_full,
        feature_mode="full",
        target_mode=best_target,
        loss=best_loss,
        params=lgb_hp,
        notes=f"Optuna-tuned LightGBM ({lgb_trials} trials)",
    )

    # 3. Optuna-tuned XGBoost (CUDA hist)
    print(f"[gbdt] Tuning XGBoost ({xgb_trials} Optuna trials, device={device})...")
    xgb_hp, xgb_tune_score = tune_xgboost(
        cv_folds_full, best_target, best_loss, n_trials=xgb_trials, device=device, seed=SEED
    )
    print(f"[gbdt] XGBoost tuned CV RMSE={xgb_tune_score:.2f}, params={xgb_hp}")
    models_summary["gbdt_xgboost"] = _evaluate_and_log_model(
        "gbdt_xgboost",
        lambda f: _fit_predict_xgb(
            f.X_tr,
            f.y_tr,
            f.X_va,
            f.dist_tr,
            f.dist_va,
            target_mode=best_target,
            loss=best_loss,
            params=xgb_hp,
            y_va=f.y_va,
            device=device,
            seed=SEED,
        ),
        _make_full_inference_fn("xgboost", best_target, best_loss, xgb_hp, device=device),
        train_df,
        val_df,
        dec_df,
        cv_folds_full,
        holdout_full,
        inf_full,
        feature_mode="full",
        target_mode=best_target,
        loss=best_loss,
        params=xgb_hp,
        notes=f"Optuna-tuned XGBoost CUDA ({xgb_trials} trials)",
    )

    # 4. Optuna-tuned CatBoost (native categoricals)
    print(f"[gbdt] Tuning CatBoost ({cb_trials} Optuna trials, native categoricals)...")
    cb_hp, cb_tune_score = tune_catboost(
        cv_folds_full, best_target, best_loss, n_trials=cb_trials, seed=SEED
    )
    print(f"[gbdt] CatBoost tuned CV RMSE={cb_tune_score:.2f}, params={cb_hp}")
    models_summary["gbdt_catboost"] = _evaluate_and_log_model(
        "gbdt_catboost",
        lambda f: _fit_predict_catboost(
            f.X_tr,
            f.cat_tr,
            f.y_tr,
            f.X_va,
            f.cat_va,
            f.dist_tr,
            f.dist_va,
            f.feature_names,
            target_mode=best_target,
            loss=best_loss,
            params=cb_hp,
            y_va=f.y_va,
            seed=SEED,
        ),
        _make_full_inference_fn("catboost", best_target, best_loss, cb_hp),
        train_df,
        val_df,
        dec_df,
        cv_folds_full,
        holdout_full,
        inf_full,
        feature_mode="full",
        target_mode=best_target,
        loss=best_loss,
        params=cb_hp,
        notes=f"Optuna-tuned CatBoost native cats ({cb_trials} trials)",
    )

    # Identify best full GBDT family by CV Mean RMSE
    gbdt_candidates = {
        "lightgbm": models_summary["gbdt_lightgbm"]["cv_mean_rmse"],
        "xgboost": models_summary["gbdt_xgboost"]["cv_mean_rmse"],
        "catboost": models_summary["gbdt_catboost"]["cv_mean_rmse"],
    }
    best_family = min(gbdt_candidates, key=gbdt_candidates.get)
    best_family_hp = {
        "lightgbm": lgb_hp,
        "xgboost": xgb_hp,
        "catboost": cb_hp,
    }[best_family]

    # Free full-mode matrices before building reduced-mode matrices
    del cv_folds_full, holdout_full, inf_full
    gc.collect()

    # 5. Reduced-feature best GBDT specifically for december-chart-inputs.csv
    print(f"[gbdt] Preparing REDUCED feature folds for best family ({best_family})...")
    cv_folds_red = prepare_folds(train_df, y, cv_split_objs, mode="reduced", use_quote_signal=False)
    holdout_red = prepare_folds(
        train_df, y, [holdout_split_obj], mode="reduced", use_quote_signal=False
    )[0]
    inf_red = prepare_inference_data(
        train_df, y, val_df, dec_df, mode="reduced", use_quote_signal=False
    )

    def _fit_pred_red(f: PreparedFold) -> np.ndarray:
        if best_family == "lightgbm":
            return _fit_predict_lgb(
                f.X_tr,
                f.y_tr,
                f.X_va,
                f.dist_tr,
                f.dist_va,
                target_mode=best_target,
                loss=best_loss,
                params=best_family_hp,
                y_va=f.y_va,
                seed=SEED,
            )
        if best_family == "xgboost":
            return _fit_predict_xgb(
                f.X_tr,
                f.y_tr,
                f.X_va,
                f.dist_tr,
                f.dist_va,
                target_mode=best_target,
                loss=best_loss,
                params=best_family_hp,
                y_va=f.y_va,
                device=device,
                seed=SEED,
            )
        return _fit_predict_catboost(
            f.X_tr,
            f.cat_tr,
            f.y_tr,
            f.X_va,
            f.cat_va,
            f.dist_tr,
            f.dist_va,
            f.feature_names,
            target_mode=best_target,
            loss=best_loss,
            params=best_family_hp,
            y_va=f.y_va,
            seed=SEED,
        )

    models_summary["gbdt_best_reduced"] = _evaluate_and_log_model(
        "gbdt_best_reduced",
        _fit_pred_red,
        _make_full_inference_fn(best_family, best_target, best_loss, best_family_hp, device=device),
        train_df,
        val_df,
        dec_df,
        cv_folds_red,
        holdout_red,
        inf_red,
        feature_mode="reduced",
        target_mode=best_target,
        loss=best_loss,
        params=best_family_hp,
        notes=f"Reduced-feature {best_family} for december-chart-inputs.csv",
    )

    summary = {
        "smoke": smoke,
        "seed": SEED,
        "mlflow_uri": MLRUNS_URI,
        "experiment_name": EXPERIMENT_NAME,
        "use_quote_signal": False,
        "best_target_mode": best_target,
        "best_loss": best_loss,
        "best_full_model": f"gbdt_{best_family}",
        "best_reduced_model": "gbdt_best_reduced",
        "target_loss_ablation": ablation,
        "models": models_summary,
    }
    if not smoke:
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
        print(f"[gbdt] Saved summary to {SUMMARY_PATH}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train classical and tuned GBDT models.")
    parser.add_argument(
        "--smoke", action="store_true", help="Fast smoke test on 6k rows / 2 trials."
    )
    parser.add_argument("--device", default="cuda", help="XGBoost device (default: cuda).")
    parser.add_argument("--lgb-trials", type=int, default=15)
    parser.add_argument("--xgb-trials", type=int, default=12)
    parser.add_argument("--cb-trials", type=int, default=8)
    args = parser.parse_args()

    summary = run_gbdt_suite(
        smoke=args.smoke,
        device=args.device,
        lgb_trials=args.lgb_trials,
        xgb_trials=args.xgb_trials,
        cb_trials=args.cb_trials,
    )
    print("\n=== GBDT Summary ===")
    for name, info in summary["models"].items():
        h = info["holdout"]
        print(
            f"{name:20s} | mode={info['feature_mode']:7s} | "
            f"HO RMSE={h['rmse']:7.2f} MAE={h['mae']:6.2f} "
            f"MAPE={h['mape']:5.2f}% R2={h['r2']:.4f} | "
            f"CV RMSE={info['cv_mean_rmse']:7.2f} | run={info['mlflow_run_id'][:8]}"
        )


if __name__ == "__main__":
    main()
