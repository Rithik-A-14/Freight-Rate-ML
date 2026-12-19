# Roadmap: Vertical Slices

Each feature follows: **Spec → Plan → Implement → Tests → Verify → Commit → Stop for approval**.

1. **Feature 1: Environment, Data Audit & EDA**
   - Set up `uv` environment with CUDA PyTorch, GBDTs (`lightgbm`, `xgboost`, `catboost`), `scikit-learn`, `optuna`, `mlflow`, `ruff`, `pytest`, `jupyter`.
   - Deep EDA notebook + automated data-quality audit (missingness, duplicates, outliers, negative/zero values, coord/distance mismatch, city/lane drift, `market_index` & `quote_signal` leakage/shift audit, target distribution & seasonality).
   - Output: `notebooks/01_eda.ipynb`, `src/freight_ml/data.py`, data-quality tests.

2. **Feature 2: Temporal Splits, Metrics & Baselines**
   - Implement expanding-window temporal CV + 2-month holdout (`splits.py`), metrics (`metrics.py`), and fast baselines (lane mean/median, Ridge/ElasticNet, rate-per-mile baseline).
   - Smoke test + baseline logged to MLflow & `docs/EXPERIMENTS.md`.
   - Verify end-to-end prediction generation + `score.py` passes with baseline.

3. **Feature 3: Feature Engineering & Target Formulation**
   - Leak-free `features.py`: haversine/bearing/detour ratio vs reported `distance`, cyclical/holiday/day-of-week calendar features, lane/origin/destination/equipment aggregations fit inside each fold, weight interactions, `market_index`/`quote_signal` regime analysis, target transform ablations (`posted_rate`, `log(posted_rate)`, `rate_per_mile`).
   - Ablation tests logged in `docs/EXPERIMENTS.md`.

4. **Feature 4: Model Zoo (Classical + GBDTs + Optuna)**
   - Linear/Spline/Huber/Quantile models, LightGBM, XGBoost (GPU `cuda`), CatBoost (GPU), ExtraTrees/HistGB.
   - Hyperparameter tuning with Optuna (time-aware CV objective, fixed seed, logged trials).

5. **Feature 5: Deep Learning (PyTorch CUDA)**
   - Tabular MLP / ResNet with entity embeddings (`pickup`, `delivery`, `equipment`) + continuous feature scaling/periodic embeddings (`PLR`-style).
   - Temporal / FT-Transformer-style attention or gated residual network (tuned for 8 GB RTX 3070).
   - Multi-seed training, cosine LR, early stopping, weight decay, Huber/MSE/Log-target ablations.
   - Explicit **reduced-feature model** ablation for `december-chart-inputs.csv` (no `market_index`/`quote_signal`).

6. **Feature 6: Ensembling, Error Analysis & Post-Processing**
   - Out-of-fold stacking / weighted blending across diverse families (GBDT + Linear + Neural).
   - Slice error analysis (by equipment, distance bucket, lane, month, holiday, missingness).
   - Post-processing checks (positivity clipping, calibration/bias check on recent months).
   - Final `validation_predictions.csv` + `december-chart-inputs.csv` + `score.py` validation.

7. **Feature 7: Technical Report & Loom Walkthrough**
   - Reproducible PDF report embedding EDA visuals, split diagram, model comparison table, error diagnostics, and `scorer_results/candidate_december.png`.
   - 2–3 min Loom script + final `README.md` run instructions + second-pass code/security review.
