# Experiment Ledger

No metric claim is valid without a logged MLflow run ID and an entry below.
Primary validation horizon mirrors the test set: **2-month future holdout (`2025-09..2025-10`)** + **expanding-window monthly CV (`2025-06..2025-10`)** (`SEED=42`).

| Run | Feature Set | Model / Family | Seed | Target | Holdout RMSE ($) | Holdout MAE ($) | Holdout MAPE (%) | Holdout R² | CV Mean RMSE ($) | MLflow Run | Notes |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| baseline_lane_median | reduced | Hierarchical Median | 42 | posted_rate | 680.58 | 163.40 | 7.24 | 0.8011 | 721.81 | `fa34ab3f` | lane+eq -> lane -> eq -> global median |
| baseline_lane_mean | reduced | Hierarchical Mean | 42 | posted_rate | 724.37 | 195.49 | 8.70 | 0.7747 | 754.02 | `04899b67` | lane+eq -> lane -> eq -> global mean |
| baseline_rate_per_mile | reduced | Hierarchical RPM Median | 42 | rate_per_mile | 675.29 | 154.80 | 6.70 | 0.8042 | 712.95 | `e03fdace` | median(rate/dist) * dist fallback |
| baseline_ridge_reduced | reduced | Ridge (alpha=10) | 42 | log1p(posted_rate) | 942.55 | 423.11 | 20.25 | 0.6185 | 926.48 | `04cbd2f2` | OHE + scaled reduced features + city coords |
| baseline_ridge_full | full | Ridge (alpha=10) | 42 | log1p(posted_rate) | 886.10 | 424.70 | 20.33 | 0.6628 | 888.04 | `0e12cdcc` | full features; dec preds from reduced Ridge |
| gbdt_ridge_spline | full | Ridge Spline* | 42 | log1p/l2 | 658.11 | 184.72 | 7.80 | 0.8140 | 646.60 | `12b7dd53` | EXCLUDED (day_of_year cap) |
| gbdt_huber_linear | full | Huber Linear* | 42 | log1p/huber | 656.09 | 176.48 | 7.44 | 0.8152 | 644.59 | `a987dd68` | EXCLUDED (day_of_year floor) |
| gbdt_histgb | full | HistGradientBoosting | 42 | rpm/l1 | 635.94 | 115.69 | 4.98 | 0.8263 | 643.25 | `36a57f5c` | rpm/l1 full features |
| gbdt_lightgbm | full | LightGBM (Optuna 12t) | 42 | rpm/l1 | 635.80 | 114.39 | 4.92 | 0.8264 | 643.04 | `f39979a2` | rpm/l1 full features |
| gbdt_xgboost | full | XGBoost CUDA (Optuna 10t) | 42 | rpm/l1 | 637.40 | 119.17 | 5.08 | 0.8255 | 643.12 | `ab60bf8b` | rpm/l1 full features |
| gbdt_catboost | full | CatBoost (Optuna 6t) | 42 | rpm/l1 | 636.51 | 117.82 | 5.09 | 0.8260 | 642.84 | `cdc02a85` | rpm/l1 full features, native cats |
| gbdt_best_reduced | reduced | CatBoost Reduced | 42 | rpm/l1 | 632.21 | 104.19 | 4.64 | 0.8284 | 642.12 | `f28cc2cc` | rpm/l1 reduced features (dec-safe) |
| dl_resnet_reduced | reduced | TabularResNet (CUDA) | 42,43,44 | rpm/mse | 631.15 | 106.02 | 4.72 | 0.8289 | 653.20 | `911fee0e` | 3-seed avg, rpm/mse, dec-safe |
| dl_resnet_full | full | TabularResNet (CUDA) | 42,43,44 | rpm/mse | 631.91 | 104.39 | 4.67 | 0.8285 | 646.39 | `87ace237` | 3-seed avg, rpm/mse, full features |
| dl_ft_transformer_full | full | FT-Transformer-Lite (CUDA) | 42,43,44 | rpm/mse | 632.94 | 111.52 | 5.04 | 0.8280 | 644.76 | `1c9fff6c` | 3-seed avg, rpm/mse, full features |
| ensemble_reduced | reduced | GBDT+DL Simplex | 42 | rpm | 632.21 | 104.19 | 4.64 | 0.8284 | 642.12 | `e374e06d` | Dec-safe blend: gbdt_best_reduced=1.000 |
| **ensemble_final** | full+reduced | **ridge_nonneg_calibrated** | 42 | rpm | **630.41** | **96.68** | **4.26** | **0.8294** | **641.49** | `927f3047` | Final val blend: gbdt_best_reduced=0.153, gbdt_lightgbm=0.156, gbdt_catboost=0.166, gbdt_xgboost=0.152, gbdt_histgb=0.150, dl_resnet_reduced=0.051, dl_resnet_full=0.079, dl_ft_transformer_full=0.107 |

*`gbdt_ridge_spline`, `gbdt_huber_linear`, `baseline_ridge_full`, and `baseline_ridge_reduced` are excluded from ensembling because linear extrapolation on `day_of_year` diverges out-of-range in Nov–Dec.
