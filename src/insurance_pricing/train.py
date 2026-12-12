"""Train locally (no AWS needed).

    python -m insurance_pricing.train --data data/raw/freMTPL2freq.csv      # from the raw CSV
    python -m insurance_pricing.train --splits-dir data/processed           # from prepare's output

Trains a Poisson GLM, the old squared-error XGBoost baseline and the Poisson
XGBoost on the same split, prints a side-by-side comparison, and saves:

    models/model.joblib         the Poisson XGBoost pipeline (production model)
    models/glm.joblib           the Poisson GLM pipeline (rating-plan benchmark)
    models/metrics.json         metrics for all three models
    models/metadata.json        library versions used for training
    models/calibration_*.csv    actual vs predicted by segment (Poisson model)
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import mean_absolute_error, mean_squared_error

from insurance_pricing import __version__, metrics
from insurance_pricing.data import TARGET, load_raw, read_splits, split
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.model import build_pipeline, fit


def evaluate(pipeline, df) -> dict:
    pred = pipeline.predict(df[RAW_COLUMNS])
    claims, expo = df["ClaimNb"].to_numpy(), df["Exposure"].to_numpy()
    return {
        # old-style metrics on the clipped target, for comparison with v1
        "mae": round(float(mean_absolute_error(df[TARGET], pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(df[TARGET], pred))), 4),
        # actuarial metrics
        "poisson_deviance": round(metrics.poisson_deviance(claims, pred, expo), 4),
        "gini": round(metrics.gini(claims, pred, expo), 4),
        # calibration: portfolio-level actual vs predicted frequency
        "actual_freq": round(float(claims.sum() / expo.sum()), 4),
        "pred_freq": round(float((pred * expo).sum() / expo.sum()), 4),
        # predicted / actual - 1: +0.05 means total claims are over-predicted by 5%
        "calibration_error": round(float((pred * expo).sum() / claims.sum() - 1), 4),
        "abs_calibration_error": round(abs(float((pred * expo).sum() / claims.sum() - 1)), 4),
        "min_prediction": round(float(pred.min()), 4),
        "rows": len(df),
    }


def _print_comparison(results: dict) -> None:
    keys = ["mae", "rmse", "poisson_deviance", "gini",
            "actual_freq", "pred_freq", "min_prediction"]
    kinds = list(results)
    print(f"\n{'TEST SET':<20}" + "".join(f"{k:>12}" for k in kinds))
    for k in keys:
        print(f"{k:<20}" + "".join(f"{results[m]['test'][k]:>12}" for m in kinds))
    print("\nlower is better: mae, rmse, poisson_deviance | higher: gini")
    print("pred_freq should match actual_freq; min_prediction should be > 0\n")


def run(train, val, test, model_dir: str = "models") -> dict:
    """Fit every model on `train`, evaluate on val/test, save artifacts to model_dir."""
    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}")

    results, models = {}, {}
    for kind in ("glm", "baseline", "poisson"):
        print(f"Training {kind} ...")
        models[kind] = fit(build_pipeline(kind), train, kind)
        results[kind] = {
            "val": evaluate(models[kind], val),
            "test": evaluate(models[kind], test),
        }
    _print_comparison(results)

    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["poisson"], out / "model.joblib")
    joblib.dump(models["glm"], out / "glm.joblib")
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    # Library versions the model was trained with; the API warns on mismatch
    (out / "metadata.json").write_text(json.dumps({
        "package": __version__,
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }, indent=2))

    # Calibration tables for the production model, on the test set
    pred = models["poisson"].predict(test[RAW_COLUMNS])
    metrics.calibration_table(test, pred, "Area").to_csv(out / "calibration_area.csv")
    metrics.calibration_table(
        test, pred, "BonusMalus", bins=[49, 60, 70, 80, 90, 100, 120, 150, 230]
    ).to_csv(out / "calibration_bonusmalus.csv")
    metrics.calibration_table(
        test, pred, "DrivAge", bins=[0, 25, 35, 50, 65, 100]
    ).to_csv(out / "calibration_drivage.csv")

    print(f"Saved model, metrics and calibration tables to {out.resolve()}")
    return results


def main(data_path: str, model_dir: str = "models") -> dict:
    """Raw CSV in: validate, split, then train."""
    print(f"Loading {data_path} ...")
    train, val, test = split(load_raw(data_path))
    return run(train, val, test, model_dir)


def main_from_splits(splits_dir: str, model_dir: str = "models") -> dict:
    """Pre-split folders in (the output of `prepare`), then train."""
    print(f"Reading splits from {splits_dir} ...")
    train, val, test = read_splits(splits_dir)
    return run(train, val, test, model_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/raw/freMTPL2freq.csv")
    parser.add_argument("--splits-dir", help="train from prepare's output instead of the raw CSV")
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()
    if args.splits_dir:
        main_from_splits(args.splits_dir, args.model_dir)
    else:
        main(args.data, args.model_dir)
