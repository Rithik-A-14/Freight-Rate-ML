<div align="center">

# Freight Rate Prediction

**Causal time-series ML pipeline predicting truckload `posted_rate` across 12,000 future loads and a 31-day fixed December lane.**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch CUDA 12.4](https://img.shields.io/badge/PyTorch-2.6%20%7C%20CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)](uv.lock)
[![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?logo=mlflow&logoColor=white)](docs/EXPERIMENTS.md)
[![Tests](https://img.shields.io/badge/pytest-36%20passed-2E8B57?logo=pytest&logoColor=white)](tests/)
[![Holdout RMSE](https://img.shields.io/badge/Holdout%20RMSE-%24630.41-064A56)](docs/EXPERIMENTS.md)

</div>

> **Assessment spec:** [`freight-rate-ml-assessment-1-.pdf`](freight-rate-ml-assessment-1-.pdf) · **Full report:** [`reports/Freight_Rate_ML_Report.pdf`](reports/Freight_Rate_ML_Report.pdf) · **Experiment ledger:** [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)

---

## Performance Snapshot

Winning model: **`ridge_nonneg_calibrated`** (`ensemble_final`, MLflow `927f3047`), blending 5 GBDTs and 3 three-seed PyTorch CUDA neural networks using non-negative Ridge weights fit strictly on expanding-window CV out-of-fold predictions.

| Metric | Best Baseline (`baseline_rate_per_mile`) | Final Ensemble (`ensemble_final`) | Improvement |
| :--- | ---: | ---: | ---: |
| **Holdout RMSE** (`2025-09..2025-10`) | `$675.29` | **`$630.41`** | `-$44.88` |
| **Holdout MAE** (`2025-09..2025-10`) | `$154.80` | **`$96.68`** | `-$58.12` |
| **Holdout MAPE** (`2025-09..2025-10`) | `6.70%` | **`4.26%`** | `-2.44 pts` |
| **Holdout R²** (`2025-09..2025-10`) | `0.8042` | **`0.8294`** | `+0.0252` |
| **CV Mean RMSE** (`2025-06..2025-10`) | `$712.95` | **`$641.49 ± $32.36`** | `-$71.46` |

December 2025 fixed lane (`december-chart-inputs.csv`, Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb): **`$812.48` to `$844.94`** (median `$833.32`, about `$2.31/mi`).

---

## Architecture & Pipeline

```mermaid
flowchart LR
    subgraph Data["1. Inputs & Audit"]
        CSV["train-test.csv (48k)\nvalidation.csv (12k)\ndecember-chart-inputs.csv (31)"]
        AUD["audit.py\nRegime & quality checks"]
    end

    subgraph Split["2. Causal Split & Features"]
        SPL["splits.py\n5-fold expanding CV\n+ 2-mo holdout"]
        FEA["features.py\nFeaturePipeline\nfull (85) / reduced (81)"]
    end

    subgraph Models["3. Model Families (MLflow)"]
        BAS["baselines.py\nMedian / Mean / RPM / Ridge"]
        GBD["models_gbdt.py\nCatBoost, LightGBM,\nXGBoost CUDA, HistGB"]
        DLN["models_dl.py\nTabularResNet (x3 seeds)\nFT-Transformer-Lite (x3 seeds)"]
    end

    subgraph Out["4. Blend, Score & Report"]
        ENS["ensemble.py\nNon-negative Ridge OOF\n(linear guard)"]
        PRD["predict.py\nCSVs & figures"]
        SCR["score.py\nUnmodified validator"]
        PDF["build_report.py\n10-page PDF report"]
    end

    CSV --> AUD --> SPL --> FEA
    FEA --> BAS & GBD & DLN
    GBD & DLN --> ENS --> PRD
    PRD --> SCR & PDF
```

### Causal Validation Timeline

Every fold asserts `train_max < val_min`. Encoders, imputers, scalers, KMeans, and KNN regressors fit inside each training fold only.

```mermaid
flowchart LR
    T["Train Window\n2025-01 to 2025-05..09"] --> CV["5-Fold Expanding CV\n2025-06 | 07 | 08 | 09 | 10"]
    CV --> HO["Untouched 2-Mo Holdout\n2025-09 to 2025-10"]
    HO --> TS["Test Window\n2025-11 to 2025-12"]
```

---

## Key Data Findings & Fixes

| Finding | Evidence in Dataset | Fix in `FeaturePipeline` |
| :--- | :--- | :--- |
| **`quote_signal` regime flip** | Alternates monthly between tracking RPM (`+0.45..+0.49`), exact inversion (`-0.43..-0.47`), and noise in Aug; Nov-Dec matches Aug noise | Disabled by default (`use_quote_signal=False`) across all primary models |
| **Negative weights** | 292 train / 145 val rows are sign-flip corruptions matching positive weight quantiles | Restored via `abs(weight)` + `weight_was_negative` flag (`corr(weight, rpm)` `0.0745 -> 0.0928`) |
| **Unseen validation cities** | 8 unseen cities in `validation.csv` (1,461 rows / 12.2%, 736 unseen lanes) | Coordinate geometry, spatial KNN/KMeans/hubs, smoothed hierarchical RPM encodings, DL `<UNK>` dropout |
| **Market regime shift** | `market_index` drops `14.4%` (`1.083 -> 0.927`) from train to validation | Excluded linear `day_of_year` models that diverged (`$162K`) or collapsed (`$1`) on Nov-Dec |
| **Detour outlier** | All 23 rows with ratio `>2.5x` are New Orleans to Shreveport (`70.0 mi` vs `7.27 mi` haversine, `9.64x`) | Clipped to `[0.5, 5.0]` with `detour_ratio_gt_2_5` flag |

---

## Visual Results

<p align="center">
  <img src="reports/figures/model_comparison.png" alt="Model comparison chart showing CV and holdout RMSE across baselines, GBDTs, deep learning models, and the final ensemble" width="820" />
</p>

<p align="center">
  <img src="scorer_results/candidate_december.png" alt="Official December 2025 fixed-lane predicted rate curve generated by unmodified score.py" width="820" />
</p>

---

## Model Comparison Summary

Selected runs from [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) (17 total MLflow runs logged at `sqlite:///mlruns/mlflow.db`, `SEED=42`):

| Run | Family | Features | Holdout RMSE | Holdout MAE | Holdout MAPE | Holdout R² | CV Mean RMSE | MLflow |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_rate_per_mile` | Hierarchical RPM Median | reduced | `$675.29` | `$154.80` | `6.70%` | `0.8042` | `$712.95` | `e03fdace` |
| `gbdt_lightgbm` | LightGBM (Optuna 12t) | full | `$635.80` | `$114.39` | `4.92%` | `0.8264` | `$643.04` | `f39979a2` |
| `gbdt_best_reduced` | CatBoost Reduced | reduced | `$632.21` | `$104.19` | `4.64%` | `0.8284` | `$642.12` | `f28cc2cc` |
| `dl_resnet_reduced` | TabularResNet (CUDA, 3-seed) | reduced | `$631.15` | `$106.02` | `4.72%` | `0.8289` | `$653.20` | `911fee0e` |
| `dl_ft_transformer_full` | FT-Transformer-Lite (CUDA, 3-seed) | full | `$632.94` | `$111.52` | `5.04%` | `0.8280` | `$644.76` | `1c9fff6c` |
| **`ensemble_final`** | **Non-neg Ridge (8 models)** | **full+reduced** | **`$630.41`** | **`$96.68`** | **`4.26%`** | **`0.8294`** | **`$641.49`** | **`927f3047`** |

> [!NOTE]
> Linear `day_of_year` models (`gbdt_ridge_spline`, `gbdt_huber_linear`, `baseline_ridge_full`, `baseline_ridge_reduced`) are excluded from ensembling by a guard in [`src/freight_ml/ensemble.py`](src/freight_ml/ensemble.py) because extrapolation beyond `day_of_year=304` causes severe blowup/collapse in Nov-Dec.

---

## Quick Start

Requires [`uv`](https://docs.astral.sh/uv/) and Python `>=3.11,<3.13`. CUDA is used automatically for XGBoost and PyTorch when available.

```bash
# 1. Install dependencies
uv sync

# 2. Run data quality audit
uv run python -m freight_ml.audit

# 3. Train baselines (hierarchical median/mean, RPM median, Ridge)
uv run python -m freight_ml.baselines

# 4. Train GBDTs with Optuna tuning (HistGB, LightGBM, XGBoost CUDA, CatBoost)
uv run python -m freight_ml.models_gbdt

# 5. Train PyTorch CUDA neural nets (3-seed TabularResNet & FT-Transformer-Lite)
uv run python -m freight_ml.models_dl

# 6. Optimize ensemble, write final CSVs & comparison figures
uv run python -m freight_ml.predict

# 7. Validate outputs with unmodified official scorer
uv run python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv

# 8. Rebuild the 10-page technical PDF report
uv run python -m freight_ml.build_report

# 9. Run linter and unit tests
uv run ruff check --ignore E501 src tests
uv run pytest -v
```

> [!TIP]
> To explore data audits interactively, open [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb). For step-by-step explanations of every design choice, see [`docs/LEARNING_GUIDE.md`](docs/LEARNING_GUIDE.md).

---

## Project Structure

```text
Freight_Rate_ML/
├── src/freight_ml/
│   ├── config.py             # Paths, random seeds, feature flags
│   ├── data.py               # CSV loaders and validation helpers
│   ├── audit.py              # Forensic data quality & regime checks
│   ├── splits.py             # Causal expanding CV, 2-mo holdout, bundle I/O
│   ├── metrics.py            # RMSE, MAE, MAPE, R² and slice diagnostics
│   ├── features.py           # Dual-mode FeaturePipeline (85 full / 81 reduced)
│   ├── baselines.py          # Hierarchical median/mean, RPM median, Ridge
│   ├── models_gbdt.py        # HistGB, Optuna LightGBM, XGBoost CUDA, CatBoost
│   ├── models_dl.py          # PyTorch CUDA TabularResNet & FT-Transformer-Lite
│   ├── ensemble.py           # OOF optimizer with linear-model exclusion guard
│   ├── predict.py            # Final CSV writers and figure generation
│   └── build_report.py       # Reproducible ReportLab PDF generator
├── notebooks/01_eda.ipynb    # Exploratory data analysis notebook
├── tests/                    # 36 pytest checks (data, splits, features, models, ensemble)
├── docs/                     # PRD, Architecture, Roadmap, Experiments, Learning Guide
├── reports/                  # PDF report, Loom script, data_audit.json, figures/
├── scorer_results/           # Official candidate_december.png from score.py
├── artifacts/preds/          # Typed .npz prediction bundles & summary JSONs
├── score.py                  # Unmodified assessment scorer
├── validation_predictions.csv
├── december-chart-inputs.csv
├── pyproject.toml
└── uv.lock
```

---

## Tech Stack

| Layer | Libraries (verified in `.venv`) |
| :--- | :--- |
| **Runtime & Packaging** | Python `3.12`, `uv`, `hatchling` |
| **Data & Features** | `numpy`, `pandas`, `scipy`, `scikit-learn 1.10.0`, `pyarrow` |
| **Gradient Boosting** | `lightgbm 4.7.0`, `xgboost 3.4.1` (CUDA), `catboost 1.2.10` |
| **Deep Learning** | `torch 2.6.0+cu124` (TabularResNet, FT-Transformer-Lite) |
| **Tuning & Tracking** | `optuna 5.1.0`, `mlflow 3.18.2` (`sqlite:///mlruns/mlflow.db`) |
| **Reporting & Visuals** | `matplotlib`, `seaborn`, `shap`, `reportlab` |
| **Quality** | `pytest` (36 tests), `ruff` |

---

## Deliverables

| File | Description |
| :--- | :--- |
| [`validation_predictions.csv`](validation_predictions.csv) | 12,000 predictions (`load_id,predicted_rate`), validated by unmodified `score.py` |
| [`december-chart-inputs.csv`](december-chart-inputs.csv) | 31 fixed December 2025 rows with `predicted_rate` filled (7 original columns preserved) |
| [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png) | Official December fixed-lane chart generated by `score.py` |
| [`reports/Freight_Rate_ML_Report.pdf`](reports/Freight_Rate_ML_Report.pdf) | 10-page technical report embedding all figures and verified MLflow metrics |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Complete ledger mapping all 17 runs to holdout/CV metrics and MLflow run IDs |
