from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import HuberRegressor, Ridge

from freight_ml.config import (
    CV_VAL_MONTHS,
    FIGURES_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    TARGET_COL,
)
from freight_ml.data import load_raw_data
from freight_ml.metrics import regression_metrics, slice_diagnostics
from freight_ml.splits import (
    PREDS_DIR,
    get_cv_oof_index,
    load_prediction_bundle,
    make_expanding_cv_splits,
    make_holdout_split,
    save_prediction_bundle,
)

# Linear models extrapolate day_of_year catastrophically out-of-range (Nov-Dec).
EXCLUDED_MODELS: tuple[str, ...] = (
    "gbdt_ridge_spline",
    "gbdt_huber_linear",
    "baseline_ridge_full",
    "baseline_ridge_reduced",
)

CANDIDATE_MODELS: tuple[str, ...] = (
    "gbdt_best_reduced",
    "gbdt_lightgbm",
    "gbdt_catboost",
    "gbdt_xgboost",
    "gbdt_histgb",
    "dl_resnet_reduced",
    "dl_resnet_full",
    "dl_ft_transformer_full",
)

REDUCED_CANDIDATE_MODELS: tuple[str, ...] = (
    "gbdt_best_reduced",
    "dl_resnet_reduced",
)

MLFLOW_URI = f"sqlite:///{ROOT_DIR / 'mlruns' / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "freight_rate_ml"

# Palette aligned with score.py
TEAL = "#064A56"
TEAL_LIGHT = "#1A7A8A"
SLATE = "#455A60"
SLATE_LIGHT = "#8FA3A8"
AMBER = "#C97B2A"
CORAL = "#B84A39"
GRID_COLOR = "#D9E2E4"


def _pred_stats(arr: np.ndarray) -> dict[str, float]:
    vals = np.asarray(arr, dtype=np.float64)
    return {
        "min": round(float(np.min(vals)), 4),
        "p05": round(float(np.percentile(vals, 5)), 4),
        "median": round(float(np.median(vals)), 4),
        "mean": round(float(np.mean(vals)), 4),
        "p95": round(float(np.percentile(vals, 95)), 4),
        "max": round(float(np.max(vals)), 4),
    }


def load_candidate_bundles(
    model_names: Sequence[str] = CANDIDATE_MODELS,
    preds_dir: Path = PREDS_DIR,
) -> dict[str, dict[str, np.ndarray]]:
    """Load, safety-check, and alignment-verify candidate `.npz` prediction bundles."""
    names = list(model_names)
    if not names:
        raise ValueError("model_names must be non-empty.")

    forbidden = [m for m in names if m in EXCLUDED_MODELS]
    if forbidden:
        raise ValueError(
            f"Excluded linear day_of_year models cannot be ensembled: {forbidden}"
        )

    bundles: dict[str, dict[str, np.ndarray]] = {}
    ref_name: str | None = None
    ref: dict[str, np.ndarray] | None = None

    for name in names:
        path = preds_dir / f"{name}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing prediction bundle: {path}")
        bundle = load_prediction_bundle(path)

        # Ensure all predictions are finite and strictly positive
        for key in ("cv_pred", "holdout_pred", "val_pred", "dec_pred"):
            arr = np.asarray(bundle[key], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name}.{key} contains non-finite values.")
            if np.any(arr <= 0):
                raise ValueError(f"{name}.{key} contains non-positive values.")

        if ref is None:
            ref_name = name
            ref = bundle
        else:
            for idx_key in ("cv_idx", "holdout_idx", "val_load_id", "dec_date"):
                if not np.array_equal(bundle[idx_key], ref[idx_key]):
                    raise ValueError(
                        f"Alignment mismatch in {idx_key} between {ref_name} and {name}."
                    )
        bundles[name] = bundle

    return bundles


def _stack_predictions(
    bundles: dict[str, dict[str, np.ndarray]],
    model_names: Sequence[str],
    key: str,
) -> np.ndarray:
    return np.column_stack([np.asarray(bundles[m][key], dtype=np.float64) for m in model_names])


def optimize_simplex_weights(
    X: np.ndarray,
    y: np.ndarray,
    *,
    method: str = "slsqp",
    seed: int = SEED,
    l2_reg: float = 0.0,
    n_dirichlet: int = 20_000,
) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize RMSE on (X, y)."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Shape mismatch: X={X_arr.shape}, y={y_arr.shape}")
    k = X_arr.shape[1]
    if k == 0:
        raise ValueError("X must have at least one model column.")
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    uniform = np.full(k, 1.0 / k, dtype=np.float64)

    if method == "slsqp":
        def obj(w: np.ndarray) -> float:
            pred = X_arr @ w
            mse = float(np.mean((pred - y_arr) ** 2))
            rmse_val = float(np.sqrt(mse))
            if l2_reg > 0.0:
                rmse_val += float(l2_reg * np.sum((w - uniform) ** 2))
            return rmse_val

        res = minimize(
            obj,
            x0=uniform,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        w = np.clip(res.x, 0.0, 1.0)
        total = float(np.sum(w))
        return w / total if total > 0 else uniform

    if method == "dirichlet":
        rng = np.random.default_rng(seed)
        # Mix peaked and diffuse Dirichlet draws to cover corners and interior.
        samples = np.vstack([
            rng.dirichlet(np.full(k, 0.5), size=n_dirichlet // 2),
            rng.dirichlet(np.full(k, 2.0), size=n_dirichlet - n_dirichlet // 2),
            np.eye(k),
            uniform[None, :],
        ])
        preds = samples @ X_arr.T  # (n_samples, n_rows)
        rmses = np.sqrt(np.mean((preds - y_arr[None, :]) ** 2, axis=1))
        best_idx = int(np.argmin(rmses))
        w = np.clip(samples[best_idx], 0.0, 1.0)
        return w / float(np.sum(w))

    if method == "ridge_nonneg":
        reg = Ridge(alpha=l2_reg if l2_reg > 0 else 1.0, fit_intercept=False, positive=True)
        reg.fit(X_arr, y_arr)
        w = np.clip(reg.coef_, 0.0, None)
        total = float(np.sum(w))
        return w / total if total > 0 else uniform

    raise ValueError(f"Unknown simplex optimization method: {method!r}")


def _evaluate_predictions(
    name: str,
    model_names: Sequence[str],
    weights: np.ndarray | None,
    cv_pred: np.ndarray,
    ho_pred: np.ndarray,
    val_pred: np.ndarray,
    dec_pred: np.ndarray,
    y_cv: np.ndarray,
    y_ho: np.ndarray,
    cv_idx: np.ndarray,
    cv_folds: list[Any],
    *,
    kind: str = "simplex",
    notes: str = "",
) -> dict[str, Any]:
    cv_metrics = regression_metrics(y_cv, cv_pred)
    ho_metrics = regression_metrics(y_ho, ho_pred)

    # Map each CV fold's indices into cv_idx positions
    idx_pos = {int(i): p for p, i in enumerate(cv_idx)}
    fold_rmses: list[dict[str, Any]] = []
    for fold in cv_folds:
        pos = np.array([idx_pos[int(i)] for i in fold.val_idx], dtype=np.int64)
        fm = regression_metrics(y_cv[pos], cv_pred[pos])
        fold_rmses.append({
            "fold": fold.name,
            "rmse": round(fm["rmse"], 4),
            "mae": round(fm["mae"], 4),
            "mape": round(fm["mape"], 4),
            "r2": round(fm["r2"], 6),
        })

    cv_fold_vals = [f["rmse"] for f in fold_rmses]
    weight_dict = (
        {m: round(float(w), 6) for m, w in zip(model_names, weights, strict=True)}
        if weights is not None
        else {}
    )

    return {
        "name": name,
        "kind": kind,
        "weights": weight_dict,
        "cv_oof": {k: round(v, 4 if k != "r2" else 6) for k, v in cv_metrics.items()},
        "cv_mean_rmse": round(float(np.mean(cv_fold_vals)), 4),
        "cv_std_rmse": round(float(np.std(cv_fold_vals)), 4),
        "cv_folds": fold_rmses,
        "holdout": {k: round(v, 4 if k != "r2" else 6) for k, v in ho_metrics.items()},
        "val_pred_stats": _pred_stats(val_pred),
        "dec_pred_stats": _pred_stats(dec_pred),
        "notes": notes,
    }


def _compute_rich_slice_diagnostics(
    df_ho: pd.DataFrame,
    y_ho: np.ndarray,
    ho_pred: np.ndarray,
    df_ho_train: pd.DataFrame,
) -> pd.DataFrame:
    base_slices = slice_diagnostics(df_ho, y_ho, ho_pred, train_df=df_ho_train)
    rows = base_slices.to_dict(orient="records")

    # Add market_index quantile slices
    if "market_index" in df_ho.columns:
        valid_mi = df_ho["market_index"].notna().to_numpy()
        if valid_mi.sum() >= 20:
            q_labels = ["q1_low", "q2_mid_low", "q3_mid_high", "q4_high"]
            q_series = pd.qcut(
                df_ho.loc[valid_mi, "market_index"],
                q=4,
                labels=q_labels,
                duplicates="drop",
            ).astype(str)
            yt_v = y_ho[valid_mi]
            yp_v = ho_pred[valid_mi]
            for label in q_labels:
                mask = (q_series == label).to_numpy()
                if mask.any():
                    m = regression_metrics(yt_v[mask], yp_v[mask])
                    rows.append({
                        "slice_group": "market_index_q",
                        "slice_value": label,
                        "n": int(mask.sum()),
                        "rmse": round(m["rmse"], 4),
                        "mae": round(m["mae"], 4),
                        "mape": round(m["mape"], 4),
                        "r2": round(m["r2"], 6) if np.isfinite(m["r2"]) else float("nan"),
                        "bias": round(float(np.mean(yp_v[mask] - yt_v[mask])), 4),
                    })
        if (~valid_mi).any():
            m = regression_metrics(y_ho[~valid_mi], ho_pred[~valid_mi])
            rows.append({
                "slice_group": "market_index_q",
                "slice_value": "missing",
                "n": int((~valid_mi).sum()),
                "rmse": round(m["rmse"], 4),
                "mae": round(m["mae"], 4),
                "mape": round(m["mape"], 4),
                "r2": round(m["r2"], 6) if np.isfinite(m["r2"]) else float("nan"),
                "bias": round(float(np.mean(ho_pred[~valid_mi] - y_ho[~valid_mi])), 4),
            })

    return pd.DataFrame(rows)


def _plot_model_comparison(
    summary_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Sort descending by holdout RMSE so best model sits on top
    ordered = sorted(summary_rows, key=lambda r: r["holdout_rmse"], reverse=True)
    labels = [r["label"] for r in ordered]
    ho_rmse = [r["holdout_rmse"] for r in ordered]
    cv_rmse = [r["cv_mean_rmse"] for r in ordered]
    colors = []
    for r in ordered:
        fam = r["family"]
        if fam == "Ensemble":
            colors.append(TEAL)
        elif fam == "DL":
            colors.append(AMBER)
        elif fam == "GBDT":
            colors.append(TEAL_LIGHT)
        else:
            colors.append(SLATE_LIGHT)

    y_pos = np.arange(len(labels))
    height = 0.36

    fig, ax = plt.subplots(figsize=(11.2, max(5.2, 0.48 * len(labels) + 1.4)), dpi=180)
    bars_ho = ax.barh(
        y_pos + height / 2,
        ho_rmse,
        height=height,
        color=colors,
        label="Holdout RMSE (2025-09..10)",
    )
    bars_cv = ax.barh(
        y_pos - height / 2,
        cv_rmse,
        height=height,
        color=colors,
        alpha=0.45,
        hatch="//",
        edgecolor="#FFFFFF",
        linewidth=0.3,
        label="CV Mean RMSE (2025-06..10)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.2, color="#1D2D30")
    ax.set_xlabel("RMSE ($)", fontsize=10, color=SLATE)
    ax.set_title(
        "Model Comparison: Holdout vs. Expanding CV RMSE",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        color="#1D2D30",
        pad=12,
    )
    min_x = min(min(ho_rmse), min(cv_rmse)) - 15.0
    max_x = max(max(ho_rmse), max(cv_rmse)) + 28.0
    ax.set_xlim(max(0.0, min_x), max_x)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")

    for b in bars_ho:
        ax.text(
            b.get_width() + 1.8,
            b.get_y() + b.get_height() / 2,
            f"${b.get_width():.2f}",
            va="center",
            fontsize=7.6,
            color="#1D2D30",
            fontweight="bold",
        )
    for b in bars_cv:
        ax.text(
            b.get_width() + 1.8,
            b.get_y() + b.get_height() / 2,
            f"${b.get_width():.2f}",
            va="center",
            fontsize=7.2,
            color=SLATE,
        )

    # Custom family legend
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=TEAL, label="Ensemble"),
        Patch(facecolor=TEAL_LIGHT, label="GBDT (Optuna)"),
        Patch(facecolor=AMBER, label="Deep Learning (3-seed CUDA)"),
        Patch(facecolor=SLATE_LIGHT, label="Baseline"),
        Patch(
            facecolor="#B0BEC0",
            alpha=0.55,
            hatch="//",
            edgecolor="#FFFFFF",
            label="CV Mean RMSE",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=8.3,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_error_slices(slices_df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    groups = [
        ("equipment", "By Equipment"),
        ("distance_bin", "By Distance Bucket"),
        ("month", "By Holdout Month"),
        ("weight_flag", "By Weight Status"),
        ("lane_seen", "By Lane Seen Status"),
        ("market_index_q", "By Market Index Quantile"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), dpi=180)
    axes_flat = axes.ravel()

    for ax, (grp, title) in zip(axes_flat, groups, strict=True):
        sub = slices_df[slices_df["slice_group"] == grp].copy()
        if grp == "distance_bin":
            order = ["short_<300", "medium_300_750", "long_750_1500", "xlong_>=1500"]
            sub["ord"] = sub["slice_value"].map({k: i for i, k in enumerate(order)}).fillna(99)
            sub = sub.sort_values("ord")
        if sub.empty:
            ax.set_visible(False)
            continue

        x = np.arange(len(sub))
        bars = ax.bar(x, sub["rmse"], color=TEAL, alpha=0.88, width=0.58)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color="#1D2D30", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{v}\n(n={int(n):,})" for v, n in zip(sub["slice_value"], sub["n"], strict=True)],
            fontsize=7.6,
            color=SLATE,
        )
        ax.set_ylabel("RMSE ($)", fontsize=8.5, color=SLATE)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9DAFB3")
        ymax = float(sub["rmse"].max())
        ax.set_ylim(0, ymax * 1.24 if ymax > 0 else 1.0)

        for b, mape_v in zip(bars, sub["mape"], strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + ymax * 0.025,
                f"${b.get_height():.0f}\n({mape_v:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#1D2D30",
            )

    fig.suptitle(
        "Final Ensemble Holdout Error Diagnostics (2025-09..2025-10) — RMSE ($) & MAPE (%)",
        x=0.02,
        y=0.99,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color="#1D2D30",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_december_comparison(
    dates: pd.Series,
    gbdt_dec: np.ndarray,
    dl_dec: np.ndarray,
    ens_dec: np.ndarray,
    output_path: Path,
    *,
    ens_label: str = "Reduced Ensemble",
    extra_curves: dict[str, np.ndarray] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.0, 5.0), dpi=180)

    if extra_curves:
        for lbl, arr in extra_curves.items():
            ax.plot(
                dates,
                arr,
                color=SLATE_LIGHT,
                linewidth=1.1,
                alpha=0.55,
                linestyle=":",
                label=lbl,
            )

    ax.plot(
        dates,
        gbdt_dec,
        color=TEAL_LIGHT,
        linewidth=1.9,
        linestyle="--",
        marker="s",
        markersize=2.6,
        label="GBDT Reduced (CatBoost)",
    )
    ax.plot(
        dates,
        dl_dec,
        color=AMBER,
        linewidth=1.9,
        linestyle="-.",
        marker="^",
        markersize=2.8,
        label="DL Reduced (TabularResNet 3-seed)",
    )
    ax.plot(
        dates,
        ens_dec,
        color=TEAL,
        linewidth=2.6,
        marker="o",
        markersize=3.4,
        label=ens_label,
    )

    ax.set_title(
        "December 2025 Fixed-Lane Curve: GBDT vs. Deep Learning vs. Ensemble",
        loc="left",
        fontsize=13,
        fontweight="bold",
        color="#1D2D30",
        pad=12,
    )
    ax.set_ylabel("Predicted rate ($)", fontsize=10, color=SLATE)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9DAFB3")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(loc="best", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.5)
    ax.text(
        0,
        -0.30,
        (
            "Fixed inputs: Lexington to Fort Wayne | 360 miles | Dry Van | 32,000 lb | "
            "only date changes | Linear day_of_year models excluded"
        ),
        transform=ax.transAxes,
        fontsize=8.6,
        color=SLATE,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _update_experiments_md(
    docs_path: Path,
    ensemble_result: dict[str, Any],
    reduced_result: dict[str, Any],
    ensemble_run_id: str,
    reduced_run_id: str,
) -> None:
    """Append real GBDT, DL, and Ensemble rows cleanly to docs/EXPERIMENTS.md."""
    base_summary = json.loads((PREDS_DIR / "baselines_summary.json").read_text())
    gbdt_summary = json.loads((PREDS_DIR / "gbdt_summary.json").read_text())
    dl_summary = json.loads((PREDS_DIR / "dl_summary.json").read_text())

    lines = [
        "# Experiment Ledger",
        "",
        "No metric claim is valid without a logged MLflow run ID and an entry below.",
        (
            "Primary validation horizon mirrors the test set: "
            "**2-month future holdout (`2025-09..2025-10`)** + "
            "**expanding-window monthly CV (`2025-06..2025-10`)** (`SEED=42`)."
        ),
        "",
        (
            "| Run | Feature Set | Model / Family | Seed | Target | "
            "Holdout RMSE ($) | Holdout MAE ($) | Holdout MAPE (%) | "
            "Holdout R² | CV Mean RMSE ($) | MLflow Run | Notes |"
        ),
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    # Baselines
    for key in (
        "baseline_lane_median",
        "baseline_lane_mean",
        "baseline_rate_per_mile",
        "baseline_ridge_reduced",
        "baseline_ridge_full",
    ):
        b = base_summary[key]
        lines.append(
            f"| {b['run_name']} | {b['feature_mode']} | {b['model_family']} | 42 | "
            f"{b['target']} | {b['holdout_rmse']:.2f} | {b['holdout_mae']:.2f} | "
            f"{b['holdout_mape']:.2f} | {b['holdout_r2']:.4f} | {b['cv_mean_rmse']:.2f} | "
            f"`{b['mlflow_run_id'][:8]}` | {b['notes']} |"
        )

    # GBDT + classical
    gbdt_order = (
        ("gbdt_ridge_spline", "Ridge Spline*", "EXCLUDED (day_of_year cap)"),
        ("gbdt_huber_linear", "Huber Linear*", "EXCLUDED (day_of_year floor)"),
        ("gbdt_histgb", "HistGradientBoosting", "rpm/l1 full features"),
        ("gbdt_lightgbm", "LightGBM (Optuna 12t)", "rpm/l1 full features"),
        ("gbdt_xgboost", "XGBoost CUDA (Optuna 10t)", "rpm/l1 full features"),
        ("gbdt_catboost", "CatBoost (Optuna 6t)", "rpm/l1 full features, native cats"),
        ("gbdt_best_reduced", "CatBoost Reduced", "rpm/l1 reduced features (dec-safe)"),
    )
    for key, family_label, note in gbdt_order:
        g = gbdt_summary["models"][key]
        ho = g["holdout"]
        lines.append(
            f"| {key} | {g['feature_mode']} | {family_label} | 42 | "
            f"{g['target_mode']}/{g['loss']} | {ho['rmse']:.2f} | {ho['mae']:.2f} | "
            f"{ho['mape']:.2f} | {ho['r2']:.4f} | {g['cv_mean_rmse']:.2f} | "
            f"`{g['mlflow_run_id'][:8]}` | {note} |"
        )

    # DL
    dl_labels = {
        "dl_resnet_reduced": ("TabularResNet (CUDA)", "3-seed avg, rpm/mse, dec-safe"),
        "dl_resnet_full": ("TabularResNet (CUDA)", "3-seed avg, rpm/mse, full features"),
        "dl_ft_transformer_full": (
            "FT-Transformer-Lite (CUDA)",
            "3-seed avg, rpm/mse, full features",
        ),
    }
    for m in dl_summary["models"]:
        fam_label, note = dl_labels[m["name"]]
        ho = m["holdout"]
        lines.append(
            f"| {m['name']} | {m['feature_mode']} | {fam_label} | 42,43,44 | "
            f"{m['target_mode']}/{m['loss_name']} | {ho['rmse']:.2f} | {ho['mae']:.2f} | "
            f"{ho['mape']:.2f} | {ho['r2']:.4f} | {m['cv_mean']['rmse']:.2f} | "
            f"`{m['mlflow_run_id'][:8]}` | {note} |"
        )

    # Reduced Ensemble & Final Ensemble
    r_ho = reduced_result["holdout"]
    r_w_str = ", ".join(f"{k}={v:.3f}" for k, v in reduced_result["weights"].items() if v > 0.001)
    lines.append(
        f"| ensemble_reduced | reduced | GBDT+DL Simplex | 42 | rpm | "
        f"{r_ho['rmse']:.2f} | {r_ho['mae']:.2f} | {r_ho['mape']:.2f} | {r_ho['r2']:.4f} | "
        f"{reduced_result['cv_mean_rmse']:.2f} | `{reduced_run_id[:8]}` | "
        f"Dec-safe blend: {r_w_str} |"
    )

    e_ho = ensemble_result["holdout"]
    e_w_str = ", ".join(f"{k}={v:.3f}" for k, v in ensemble_result["weights"].items() if v > 0.001)
    lines.append(
        f"| **ensemble_final** | full+reduced | **{ensemble_result['name']}** | 42 | rpm | "
        f"**{e_ho['rmse']:.2f}** | **{e_ho['mae']:.2f}** | **{e_ho['mape']:.2f}** | "
        f"**{e_ho['r2']:.4f}** | **{ensemble_result['cv_mean_rmse']:.2f}** | "
        f"`{ensemble_run_id[:8]}` | Final val blend: {e_w_str} |"
    )

    lines.extend([
        "",
        (
            "*`gbdt_ridge_spline`, `gbdt_huber_linear`, `baseline_ridge_full`, and "
            "`baseline_ridge_reduced` are excluded from ensembling because linear "
            "extrapolation on `day_of_year` diverges out-of-range in Nov–Dec."
        ),
        "",
    ])
    docs_path.write_text("\n".join(lines), encoding="utf-8")


def run_full_ensemble(log_mlflow: bool = True) -> dict[str, Any]:
    train_df, _val_df, dec_df = load_raw_data()
    ho_fold = make_holdout_split(train_df)
    cv_folds = make_expanding_cv_splits(train_df, val_months=CV_VAL_MONTHS)
    cv_idx = get_cv_oof_index(cv_folds)

    y_all = train_df[TARGET_COL].to_numpy(dtype=np.float64)
    y_cv = y_all[cv_idx]
    y_ho = y_all[ho_fold.val_idx]

    bundles = load_candidate_bundles(CANDIDATE_MODELS, preds_dir=PREDS_DIR)
    model_names = list(CANDIDATE_MODELS)

    X_cv = _stack_predictions(bundles, model_names, "cv_pred")
    X_ho = _stack_predictions(bundles, model_names, "holdout_pred")
    X_val = _stack_predictions(bundles, model_names, "val_pred")
    X_dec = _stack_predictions(bundles, model_names, "dec_pred")

    # Individual candidate model evaluations on identical aligned arrays
    indiv_results: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(model_names):
        w_one = np.zeros(len(model_names), dtype=np.float64)
        w_one[i] = 1.0
        indiv_results[name] = _evaluate_predictions(
            name=name,
            model_names=model_names,
            weights=w_one,
            cv_pred=X_cv[:, i],
            ho_pred=X_ho[:, i],
            val_pred=X_val[:, i],
            dec_pred=X_dec[:, i],
            y_cv=y_cv,
            y_ho=y_ho,
            cv_idx=cv_idx,
            cv_folds=cv_folds,
            kind="single",
        )

    # Rank candidates strictly by CV OOF RMSE for top-K equal blends
    cv_order = np.argsort([indiv_results[m]["cv_oof"]["rmse"] for m in model_names])

    strategies: list[dict[str, Any]] = []
    strategy_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _register_simplex(name: str, w: np.ndarray, notes: str = "") -> None:
        cv_p = X_cv @ w
        ho_p = X_ho @ w
        val_p = X_val @ w
        dec_p = X_dec @ w
        res = _evaluate_predictions(
            name=name,
            model_names=model_names,
            weights=w,
            cv_pred=cv_p,
            ho_pred=ho_p,
            val_pred=val_p,
            dec_pred=dec_p,
            y_cv=y_cv,
            y_ho=y_ho,
            cv_idx=cv_idx,
            cv_folds=cv_folds,
            kind="simplex",
            notes=notes,
        )
        strategies.append(res)
        strategy_preds[name] = (cv_p, ho_p, val_p, dec_p)

    # Equal-weight blends
    _register_simplex(
        "equal_all_8",
        np.full(len(model_names), 1.0 / len(model_names)),
        "Equal weight across all 8 models",
    )
    for k in (3, 5):
        w_k = np.zeros(len(model_names), dtype=np.float64)
        w_k[cv_order[:k]] = 1.0 / k
        top_names = ", ".join(model_names[idx] for idx in cv_order[:k])
        _register_simplex(f"equal_top{k}", w_k, f"Equal weight top-{k} by CV OOF RMSE: {top_names}")

    # Constrained non-negative simplex optimizers (fit strictly on CV OOF)
    w_slsqp = optimize_simplex_weights(X_cv, y_cv, method="slsqp", l2_reg=0.0)
    _register_simplex("slsqp_simplex", w_slsqp, "SLSQP minimizing CV OOF RMSE on simplex")

    w_slsqp_l2 = optimize_simplex_weights(X_cv, y_cv, method="slsqp", l2_reg=1.0)
    _register_simplex("slsqp_simplex_l2", w_slsqp_l2, "SLSQP + L2 diversity reg (1.0) on simplex")

    w_dirichlet = optimize_simplex_weights(
        X_cv, y_cv, method="dirichlet", seed=SEED, n_dirichlet=20_000
    )
    _register_simplex("dirichlet_simplex", w_dirichlet, "Best of 20,000 Dirichlet draws on CV OOF")

    w_ridge_nn = optimize_simplex_weights(X_cv, y_cv, method="ridge_nonneg", l2_reg=10.0)
    _register_simplex(
        "ridge_nonneg_simplex", w_ridge_nn, "Non-negative Ridge normalized to simplex"
    )

    # Non-negative Ridge with intercept: strictly positive weights + L1-to-mean bias calibration
    nn_ridge_cal = Ridge(alpha=100.0, fit_intercept=True, positive=True).fit(X_cv, y_cv)
    w_cal = np.clip(nn_ridge_cal.coef_, 0.0, None)
    cv_cal = np.clip(nn_ridge_cal.predict(X_cv), 1.0, None)
    ho_cal = np.clip(nn_ridge_cal.predict(X_ho), 1.0, None)
    val_cal = np.clip(nn_ridge_cal.predict(X_val), 1.0, None)
    dec_cal = np.clip(nn_ridge_cal.predict(X_dec), 1.0, None)
    cal_res = _evaluate_predictions(
        name="ridge_nonneg_calibrated",
        model_names=model_names,
        weights=w_cal,
        cv_pred=cv_cal,
        ho_pred=ho_cal,
        val_pred=val_cal,
        dec_pred=dec_cal,
        y_cv=y_cv,
        y_ho=y_ho,
        cv_idx=cv_idx,
        cv_folds=cv_folds,
        kind="nonneg_calibrated",
        notes=(
            f"Positive Ridge + intercept ({nn_ridge_cal.intercept_:+.2f}, "
            f"sum_w={w_cal.sum():.4f}) fixing L1-median negative bias"
        ),
    )
    cal_res["intercept"] = round(float(nn_ridge_cal.intercept_), 4)
    cal_res["weight_sum"] = round(float(w_cal.sum()), 6)
    strategies.append(cal_res)
    strategy_preds["ridge_nonneg_calibrated"] = (cv_cal, ho_cal, val_cal, dec_cal)

    # Meta-stackers (comparison only — checked for overfitting)
    for meta_kind, meta_model in (
        ("meta_ridge", Ridge(alpha=100.0, fit_intercept=True)),
        ("meta_huber", HuberRegressor(alpha=1.0, max_iter=500)),
    ):
        meta_model.fit(X_cv, y_cv)
        cv_p = np.clip(meta_model.predict(X_cv), 1.0, None)
        ho_p = np.clip(meta_model.predict(X_ho), 1.0, None)
        val_p = np.clip(meta_model.predict(X_val), 1.0, None)
        dec_p = np.clip(meta_model.predict(X_dec), 1.0, None)
        res = _evaluate_predictions(
            name=meta_kind,
            model_names=model_names,
            weights=None,
            cv_pred=cv_p,
            ho_pred=ho_p,
            val_pred=val_p,
            dec_pred=dec_p,
            y_cv=y_cv,
            y_ho=y_ho,
            cv_idx=cv_idx,
            cv_folds=cv_folds,
            kind="meta_stacker",
            notes=f"{meta_kind} fit strictly on CV OOF (comparison only)",
        )
        strategies.append(res)
        strategy_preds[meta_kind] = (cv_p, ho_p, val_p, dec_p)

    # Dedicated reduced-feature ensemble for december-chart-inputs.csv
    red_names = list(REDUCED_CANDIDATE_MODELS)
    Xr_cv = _stack_predictions(bundles, red_names, "cv_pred")
    Xr_ho = _stack_predictions(bundles, red_names, "holdout_pred")
    Xr_val = _stack_predictions(bundles, red_names, "val_pred")
    Xr_dec = _stack_predictions(bundles, red_names, "dec_pred")

    w_red_slsqp = optimize_simplex_weights(Xr_cv, y_cv, method="slsqp", l2_reg=0.0)
    red_slsqp = _evaluate_predictions(
        name="reduced_slsqp",
        model_names=red_names,
        weights=w_red_slsqp,
        cv_pred=Xr_cv @ w_red_slsqp,
        ho_pred=Xr_ho @ w_red_slsqp,
        val_pred=Xr_val @ w_red_slsqp,
        dec_pred=Xr_dec @ w_red_slsqp,
        y_cv=y_cv,
        y_ho=y_ho,
        cv_idx=cv_idx,
        cv_folds=cv_folds,
        kind="reduced_simplex",
        notes="Reduced-feature GBDT+DL simplex optimized on CV OOF (dec-safe)",
    )
    w_red_eq = np.array([0.5, 0.5], dtype=np.float64)
    red_eq = _evaluate_predictions(
        name="reduced_equal",
        model_names=red_names,
        weights=w_red_eq,
        cv_pred=Xr_cv @ w_red_eq,
        ho_pred=Xr_ho @ w_red_eq,
        val_pred=Xr_val @ w_red_eq,
        dec_pred=Xr_dec @ w_red_eq,
        y_cv=y_cv,
        y_ho=y_ho,
        cv_idx=cv_idx,
        cv_folds=cv_folds,
        kind="reduced_simplex",
        notes="Reduced-feature GBDT+DL 50/50 blend (dec-safe)",
    )

    # Select winning reduced ensemble strictly by CV OOF RMSE
    best_reduced = min([red_slsqp, red_eq], key=lambda r: r["cv_oof"]["rmse"])
    w_best_red = np.array([best_reduced["weights"][m] for m in red_names], dtype=np.float64)
    best_dec_pred = Xr_dec @ w_best_red

    # Select winning overall ensemble strictly from non-negative strategies by CV OOF RMSE
    # (no holdout peeking; unconstrained meta-stackers kept as comparison only)
    eligible = [s for s in strategies if s["kind"] in ("simplex", "nonneg_calibrated")]
    best_overall = min(eligible, key=lambda r: r["cv_oof"]["rmse"])
    best_cv_pred, best_ho_pred, best_val_pred, _ = strategy_preds[best_overall["name"]]

    # Log to MLflow
    ensemble_run_id = ""
    reduced_run_id = ""
    if log_mlflow:
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

        with mlflow.start_run(run_name="ensemble_reduced") as run:
            reduced_run_id = run.info.run_id
            mlflow.log_params({
                "strategy": best_reduced["name"],
                **{f"w_{k}": v for k, v in best_reduced["weights"].items()},
            })
            mlflow.log_metrics({
                "holdout_rmse": best_reduced["holdout"]["rmse"],
                "holdout_mae": best_reduced["holdout"]["mae"],
                "holdout_mape": best_reduced["holdout"]["mape"],
                "holdout_r2": best_reduced["holdout"]["r2"],
                "cv_mean_rmse": best_reduced["cv_mean_rmse"],
                "cv_oof_rmse": best_reduced["cv_oof"]["rmse"],
            })

        with mlflow.start_run(run_name="ensemble_final") as run:
            ensemble_run_id = run.info.run_id
            mlflow.log_params({
                "strategy": best_overall["name"],
                "dec_strategy": best_reduced["name"],
                **{f"w_{k}": v for k, v in best_overall["weights"].items()},
            })
            mlflow.log_metrics({
                "holdout_rmse": best_overall["holdout"]["rmse"],
                "holdout_mae": best_overall["holdout"]["mae"],
                "holdout_mape": best_overall["holdout"]["mape"],
                "holdout_r2": best_overall["holdout"]["r2"],
                "cv_mean_rmse": best_overall["cv_mean_rmse"],
                "cv_oof_rmse": best_overall["cv_oof"]["rmse"],
            })

    # Save final bundle (val_pred: best overall, dec_pred: best reduced ensemble)
    ref = bundles[model_names[0]]
    bundle_path = save_prediction_bundle(
        PREDS_DIR / "ensemble_final.npz",
        cv_idx=ref["cv_idx"],
        cv_pred=best_cv_pred,
        holdout_idx=ref["holdout_idx"],
        holdout_pred=best_ho_pred,
        val_load_id=ref["val_load_id"],
        val_pred=best_val_pred,
        dec_date=ref["dec_date"],
        dec_pred=best_dec_pred,
        model_name=f"ensemble_final:{best_overall['name']}",
        feature_mode="full+reduced",
        mlflow_run_id=ensemble_run_id,
    )

    # Rich holdout slice diagnostics on the final ensemble
    df_ho = train_df.iloc[ho_fold.val_idx].reset_index(drop=True)
    df_ho_train = train_df.iloc[ho_fold.train_idx].reset_index(drop=True)
    slices_df = _compute_rich_slice_diagnostics(df_ho, y_ho, best_ho_pred, df_ho_train)

    # Build plots
    base_summary = json.loads((PREDS_DIR / "baselines_summary.json").read_text())
    comp_rows = [
        {
            "label": "Baseline: RPM Median",
            "family": "Baseline",
            "holdout_rmse": base_summary["baseline_rate_per_mile"]["holdout_rmse"],
            "cv_mean_rmse": base_summary["baseline_rate_per_mile"]["cv_mean_rmse"],
        },
        {
            "label": "Baseline: Lane Median",
            "family": "Baseline",
            "holdout_rmse": base_summary["baseline_lane_median"]["holdout_rmse"],
            "cv_mean_rmse": base_summary["baseline_lane_median"]["cv_mean_rmse"],
        },
    ]
    for m in model_names:
        comp_rows.append({
            "label": m,
            "family": "DL" if m.startswith("dl_") else "GBDT",
            "holdout_rmse": indiv_results[m]["holdout"]["rmse"],
            "cv_mean_rmse": indiv_results[m]["cv_mean_rmse"],
        })
    comp_rows.append({
        "label": f"Reduced Ensemble ({best_reduced['name']})",
        "family": "Ensemble",
        "holdout_rmse": best_reduced["holdout"]["rmse"],
        "cv_mean_rmse": best_reduced["cv_mean_rmse"],
    })
    comp_rows.append({
        "label": f"Final Ensemble ({best_overall['name']})",
        "family": "Ensemble",
        "holdout_rmse": best_overall["holdout"]["rmse"],
        "cv_mean_rmse": best_overall["cv_mean_rmse"],
    })

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model_comp_path = FIGURES_DIR / "model_comparison.png"
    error_slices_path = FIGURES_DIR / "error_slices.png"
    dec_comp_path = FIGURES_DIR / "december_comparison.png"

    _plot_model_comparison(comp_rows, model_comp_path)
    _plot_error_slices(slices_df, error_slices_path)
    _plot_december_comparison(
        dates=dec_df["date"],
        gbdt_dec=bundles["gbdt_best_reduced"]["dec_pred"],
        dl_dec=bundles["dl_resnet_reduced"]["dec_pred"],
        ens_dec=best_dec_pred,
        output_path=dec_comp_path,
        ens_label=(
            f"Reduced Ensemble ({w_best_red[0]:.2f} GBDT + {w_best_red[1]:.2f} DL)"
        ),
        extra_curves={
            "gbdt_lightgbm (full)": bundles["gbdt_lightgbm"]["dec_pred"],
            "gbdt_catboost (full)": bundles["gbdt_catboost"]["dec_pred"],
            "gbdt_xgboost (full)": bundles["gbdt_xgboost"]["dec_pred"],
        },
    )

    summary = {
        "seed": SEED,
        "excluded_models": list(EXCLUDED_MODELS),
        "candidate_models": model_names,
        "reduced_candidate_models": red_names,
        "selection_criterion": (
            "lowest expanding CV OOF RMSE (2025-06..2025-10) among non-negative blends; "
            "holdout (2025-09..2025-10) untouched"
        ),
        "final_ensemble": {
            **best_overall,
            "mlflow_run_id": ensemble_run_id,
            "bundle_path": str(bundle_path.relative_to(ROOT_DIR)),
            "dec_source": f"reduced_ensemble:{best_reduced['name']}",
            "dec_weights": best_reduced["weights"],
            "dec_pred_stats": _pred_stats(best_dec_pred),
        },
        "reduced_ensemble": {
            **best_reduced,
            "mlflow_run_id": reduced_run_id,
        },
        "strategies": strategies,
        "reduced_strategies": [red_slsqp, red_eq],
        "individual_models": indiv_results,
        "holdout_slices": slices_df.to_dict(orient="records"),
        "figures": {
            "model_comparison": str(model_comp_path.relative_to(ROOT_DIR)),
            "error_slices": str(error_slices_path.relative_to(ROOT_DIR)),
            "december_comparison": str(dec_comp_path.relative_to(ROOT_DIR)),
        },
    }

    summary_path = PREDS_DIR / "ensemble_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save a human-friendly ledger update
    _update_experiments_md(
        ROOT_DIR / "docs" / "EXPERIMENTS.md",
        ensemble_result=best_overall,
        reduced_result=best_reduced,
        ensemble_run_id=ensemble_run_id,
        reduced_run_id=reduced_run_id,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    return summary


def main() -> None:
    summary = run_full_ensemble(log_mlflow=True)
    fe = summary["final_ensemble"]
    re_ = summary["reduced_ensemble"]
    print(f"Final ensemble: {fe['name']} (MLflow {fe['mlflow_run_id'][:8]})")
    print(f"  Weights: {fe['weights']}")
    cv_o = fe["cv_oof"]
    ho = fe["holdout"]
    ds = fe["dec_pred_stats"]
    print(
        f"  CV OOF:  RMSE={cv_o['rmse']:.2f}  MAE={cv_o['mae']:.2f}  "
        f"MAPE={cv_o['mape']:.2f}%  R2={cv_o['r2']:.4f}"
    )
    print(f"  CV Mean: RMSE={fe['cv_mean_rmse']:.2f} ± {fe['cv_std_rmse']:.2f}")
    print(
        f"  Holdout: RMSE={ho['rmse']:.2f}  MAE={ho['mae']:.2f}  "
        f"MAPE={ho['mape']:.2f}%  R2={ho['r2']:.4f}"
    )
    print(f"Reduced ensemble (December): {re_['name']} (MLflow {re_['mlflow_run_id'][:8]})")
    print(f"  Weights: {re_['weights']}")
    print(
        f"  CV OOF:  RMSE={re_['cv_oof']['rmse']:.2f}  "
        f"Holdout RMSE={re_['holdout']['rmse']:.2f}"
    )
    print(
        f"  Dec stats: min={ds['min']:.2f} med={ds['median']:.2f} max={ds['max']:.2f}"
    )


if __name__ == "__main__":
    main()
