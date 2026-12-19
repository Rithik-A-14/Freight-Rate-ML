# Architecture: Freight Rate ML Pipeline

## 1. Constraints & Hardware
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU (8 GB VRAM, CUDA)
- **CPU / RAM:** 16 cores, 14 GiB RAM (keep batch sizes / in-memory copies lean; avoid loading duplicate full frames)
- **File layout preserved:** Starter CSVs and `score.py` remain at repo root. All new code lives in `src/`, `notebooks/`, `tests/`, `docs/`, and `reports/`.

## 2. Directory Layout
```text
Freight_Rate_ML/
├── pyproject.toml / uv.lock      # Managed via uv (CUDA PyTorch + ML/DL stack)
├── requirements.txt              # Scorer deps preserved as-is
├── score.py                      # Unmodified assessment validator
├── train-test.csv                # 48,000 rows (2025-01-01 to 2025-10-31)
├── validation.csv                # 12,000 rows (2025-11-01 to 2025-12-31)
├── validation-predictions-template.csv
├── december-chart-inputs.csv     # 31 rows (2025-12-01 to 2025-12-31), reduced features
├── docs/
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   ├── ROADMAP.md
│   └── EXPERIMENTS.md
├── notebooks/                    # Exploratory & visual analysis notebooks
├── src/freight_ml/
│   ├── config.py                 # Paths, fixed seeds, split boundaries
│   ├── data.py                   # Loading, schema validation, data-quality cleaning
│   ├── splits.py                 # Temporal expanding-window CV + 2-month holdout
│   ├── features.py               # Leak-free feature pipeline (geo, calendar, lanes, market)
│   ├── metrics.py                # RMSE, MAE, MAPE, R², residual/slice diagnostics
│   ├── models/                   # Baselines, linear/GAM, GBDTs (LGB/XGB/Cat), PyTorch DL
│   ├── train.py                  # Unified CLI training & MLflow logging
│   ├── ensemble.py               # OOF stacking / weighted blending & post-processing
│   └── predict.py                # Generates validation_predictions.csv & december chart CSV
├── tests/                        # pytest unit & contract tests (leakage, schema, positivity)
└── reports/                      # Final PDF report, figures, Loom outline
```

## 3. Data & Inference Architecture
- **Observed split reality:** `train-test.csv` spans `2025-01-01` → `2025-10-31`; `validation.csv` spans `2025-11-01` → `2025-12-31` (strictly future, 2-month horizon).
- **CV design:**
  - **Primary holdout:** Train `2025-01..2025-08` → Val `2025-09..2025-10` (mirrors the exact 2-month future horizon).
  - **Rolling temporal CV:** Expanding-window monthly folds (e.g., val months Jun, Jul, Aug, Sep, Oct) to measure stability across seasonality and distribution shift.
- **Two inference regimes:**
  1. **`validation.csv`:** Full feature set (with null-safe imputation for `weight` and `market_index`, plus audited handling of `quote_signal`).
  2. **`december-chart-inputs.csv`:** Only `(pickup, delivery, distance, equipment, weight, date)` provided. Coordinates are looked up deterministically from training city coordinates; missing `market_index` / `quote_signal` are handled explicitly via a dedicated reduced-feature model OR clean out-of-time conditional imputation (decided and ablated in Feature 2/5, never fabricated).

## 4. Tracking & Quality Gates
- **Experiment tracking:** Local **MLflow** (`mlruns/`, gitignored) + summary ledger in `docs/EXPERIMENTS.md`.
- **Code quality:** `ruff` (lint/format), `pytest` (unit + leakage + output contract tests), `score.py` (official validator).
- **Fixed seeds:** `SEED = 42` propagated across Python, NumPy, PyTorch, LightGBM, XGBoost, CatBoost, and Optuna.
