"""Drift check: has the incoming data (or the model's output) moved away from training?

    python -m insurance_pricing.monitor --reference data/processed/train/train.csv \
        --current recent_policies.csv --model-dir models --output-dir monitoring

For each input feature, and for the model's predictions, this computes the
Population Stability Index (PSI) between the reference data (what the model was
trained on) and the current data. PSI is the same measure pricing teams use to
compare a book of business to a prior period.

    PSI < 0.10        OK     no meaningful shift
    0.10 - 0.25       WARN   worth a look
    > 0.25            ALERT  the data the model sees no longer looks like what it learned from

Writes drift_report.json. Like the other commands, it only reads and writes
ordinary files, so it runs the same on a laptop or in a SageMaker job.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from insurance_pricing.evaluate import extract_if_needed
from insurance_pricing.features import RAW_COLUMNS

NUMERIC = ["DrivAge", "VehAge", "VehPower", "BonusMalus", "Density"]
CATEGORICAL = ["Area", "VehGas"]
WARN_PSI = 0.10
ALERT_PSI = 0.25
N_BINS = 10
EPS = 1e-4  # keeps empty bins from producing log(0)


def _shares(counts: np.ndarray) -> np.ndarray:
    return np.clip(counts / counts.sum(), EPS, None)


def _psi_from_counts(reference: np.ndarray, current: np.ndarray) -> float:
    ref, cur = _shares(reference), _shares(current)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = N_BINS) -> float:
    """Bins come from the reference data's quantiles, so each bin holds ~10% of it."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    return _psi_from_counts(ref_counts, cur_counts)


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    levels = sorted(set(reference.unique()) | set(current.unique()))
    ref_counts = reference.value_counts().reindex(levels, fill_value=0).to_numpy(dtype=float)
    cur_counts = current.value_counts().reindex(levels, fill_value=0).to_numpy(dtype=float)
    return _psi_from_counts(ref_counts, cur_counts)


def status_for(psi: float) -> str:
    if psi >= ALERT_PSI:
        return "ALERT"
    if psi >= WARN_PSI:
        return "WARN"
    return "OK"


def _worst(statuses: list[str]) -> str:
    for level in ("ALERT", "WARN"):
        if level in statuses:
            return level
    return "OK"


def compare(reference: pd.DataFrame, current: pd.DataFrame, model=None) -> dict:
    missing = [c for c in RAW_COLUMNS if c not in reference.columns or c not in current.columns]
    if missing:
        raise ValueError(f"Both files need these columns: {missing}")

    features = {}
    for col in NUMERIC:
        value = psi_numeric(reference[col], current[col])
        features[col] = {
            "psi": round(value, 4), "status": status_for(value),
            "mean_reference": round(float(reference[col].mean()), 4),
            "mean_current": round(float(current[col].mean()), 4),
        }
    for col in CATEGORICAL:
        value = psi_categorical(reference[col], current[col])
        features[col] = {"psi": round(value, 4), "status": status_for(value)}

    report = {
        "thresholds": {"warn": WARN_PSI, "alert": ALERT_PSI},
        "rows": {"reference": len(reference), "current": len(current)},
        "features": features,
    }
    statuses = [f["status"] for f in features.values()]

    if model is not None:
        ref_pred = np.asarray(model.predict(reference[RAW_COLUMNS]), dtype=float)
        cur_pred = np.asarray(model.predict(current[RAW_COLUMNS]), dtype=float)
        value = psi_numeric(pd.Series(ref_pred), pd.Series(cur_pred))
        report["predictions"] = {
            "psi": round(value, 4), "status": status_for(value),
            "mean_reference": round(float(ref_pred.mean()), 4),
            "mean_current": round(float(cur_pred.mean()), 4),
        }
        statuses.append(report["predictions"]["status"])

    report["status"] = _worst(statuses)
    return report


def run(reference_csv: str, current_csv: str, output_dir: str, model_dir: str | None = None) -> dict:
    model = None
    if model_dir:
        extract_if_needed(Path(model_dir))
        model = joblib.load(Path(model_dir) / "model.joblib")
    report = compare(pd.read_csv(reference_csv), pd.read_csv(current_csv), model)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(report, indent=2))
    print_summary(report)
    return report


def print_summary(report: dict) -> None:
    print(f"Drift status: {report['status']}  "
          f"({report['rows']['current']:,} current vs {report['rows']['reference']:,} reference rows)\n")
    print(f"{'':<14}{'PSI':>8}  status")
    for name, info in report["features"].items():
        print(f"{name:<14}{info['psi']:>8.4f}  {info['status']}")
    if "predictions" in report:
        p = report["predictions"]
        print(f"{'predictions':<14}{p['psi']:>8.4f}  {p['status']}"
              f"   (mean {p['mean_reference']:.4f} -> {p['mean_current']:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True, help="CSV the model was trained on (e.g. train.csv)")
    parser.add_argument("--current", required=True, help="CSV of recent policies to compare")
    parser.add_argument("--model-dir", help="optional: also check whether the predictions moved")
    parser.add_argument("--output-dir", default="monitoring")
    parser.add_argument("--fail-on-alert", action="store_true", help="exit with code 1 if status is ALERT")
    args = parser.parse_args()
    result = run(args.reference, args.current, args.output_dir, args.model_dir)
    if args.fail_on_alert and result["status"] == "ALERT":
        sys.exit(1)
