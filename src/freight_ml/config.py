from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
TRAIN_PATH = ROOT_DIR / "train-test.csv"
VALIDATION_PATH = ROOT_DIR / "validation.csv"
TEMPLATE_PATH = ROOT_DIR / "validation-predictions-template.csv"
DECEMBER_INPUT_PATH = ROOT_DIR / "december-chart-inputs.csv"
VALIDATION_PRED_PATH = ROOT_DIR / "validation_predictions.csv"
SCORER_DIR = ROOT_DIR / "scorer_results"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42
TARGET_COL = "posted_rate"
ID_COL = "load_id"
DATE_COL = "date"

HOLDOUT_START = "2025-09-01"
HOLDOUT_END = "2025-10-31"
# Expanding-window monthly validation months for temporal CV
CV_VAL_MONTHS = [
    "2025-06",
    "2025-07",
    "2025-08",
    "2025-09",
    "2025-10",
]

CAT_COLS = ["pickup", "delivery", "equipment"]
NUM_COLS_FULL = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]
NUM_COLS_REDUCED = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
]
