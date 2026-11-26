"""Train locally (no AWS needed).

    python -m insurance_pricing.train --data data/raw/freMTPL2freq.csv

Writes models/model.joblib (the whole pipeline) and models/metrics.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from insurance_pricing.data import TARGET, load_raw, split
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.model import build_pipeline


def _metrics(pipeline, df) -> dict:
    pred = pipeline.predict(df[RAW_COLUMNS])
    y = df[TARGET]
    return {
        "mae": round(float(mean_absolute_error(y, pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 4),
        "mean_frequency": round(float(y.mean()), 4),
        "mean_prediction": round(float(pred.mean()), 4),
        "min_prediction": round(float(pred.min()), 4),
        "rows": int(len(df)),
    }


def main(data_path: str, model_dir: str = "models") -> dict:
    print(f"Loading {data_path} ...")
    df = load_raw(data_path)
    train, val, test = split(df)
    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    print("Training ...")
    pipeline = build_pipeline()
    pipeline.fit(train[RAW_COLUMNS], train[TARGET])

    results = {"val": _metrics(pipeline, val), "test": _metrics(pipeline, test)}
    print(json.dumps(results, indent=2))

    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"Saved model + metrics to {out.resolve()}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/freMTPL2freq.csv")
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()
    main(args.data, args.model_dir)
