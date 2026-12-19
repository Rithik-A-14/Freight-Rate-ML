from __future__ import annotations

import json
from pathlib import Path

from freight_ml.config import REPORTS_DIR
from freight_ml.data import audit_dataframe, detect_drift, load_raw_data


def run_audit(output_path: Path = REPORTS_DIR / "data_audit.json") -> dict:
    train, val, dec = load_raw_data()
    summary = {
        "train": audit_dataframe(train, "train-test.csv"),
        "validation": audit_dataframe(val, "validation.csv"),
        "december": audit_dataframe(dec, "december-chart-inputs.csv"),
        "drift_train_to_val": detect_drift(train, val),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    result = run_audit()
    print(json.dumps(result, indent=2))
