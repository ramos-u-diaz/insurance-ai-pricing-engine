"""Does fixing the GLM's coarse bands close the gap to XGBoost?

The segment comparison pointed at two bands: vehicle age "New" (which lumps ages 0 and 1) and
bonus-malus "50-59" (whose right-inclusive bin also swallows bonus-malus 60). This refits the GLM
with those bands split, one fix at a time, and scores everything on the test split.

    python -m insurance_pricing.bands --splits-dir data/processed --model-dir models
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from insurance_pricing.data import read_splits
from insurance_pricing.features import (
    CATEGORIES,
    FEATURE_SETS,
    RAW_COLUMNS,
    add_features,
)
from insurance_pricing.model import fit
from insurance_pricing.train import evaluate

# (bin edges, labels). pd.cut is right-inclusive: (49, 50] is exactly 50, (59, 60] is exactly 60
VEHAGE_SPLIT = ([-1, 0, 1, 5, 10, 20, 100], ["0", "1", "2-5", "6-10", "11-20", "21+"])
BM_SPLIT = (
    [49, 50, 59, 60, 70, 80, 90, 100, 120, 150, 230],
    ["50", "51-59", "60", "61-70", "71-80", "81-90", "91-100", "101-120", "121-150", "151+"],
)


def add_band_features(df: pd.DataFrame, vehage=None, bm=None) -> pd.DataFrame:
    """The usual features, with the vehicle-age and/or bonus-malus bands replaced."""
    out = add_features(df)
    if vehage is not None:
        out["VehAge_Group"] = pd.cut(out["VehAge"], bins=vehage[0], labels=vehage[1]).astype(object)
    if bm is not None:
        out["BonusMalus_Group"] = pd.cut(out["BonusMalus"], bins=bm[0], labels=bm[1]).astype(object)
    return out


def build_banded_glm(vehage=None, bm=None, alpha: float = 1e-6) -> Pipeline:
    """The current GLM, with optional replacement bands. Same tiny ridge and tolerance throughout,
    so differences between variants come from the bands and nothing else."""
    spec = FEATURE_SETS["glm"]
    categories = dict(CATEGORIES)
    if vehage is not None:
        categories["VehAge_Group"] = vehage[1]
    if bm is not None:
        categories["BonusMalus_Group"] = bm[1]
    encode = ColumnTransformer(
        [
            ("num", "passthrough", spec["numeric"]),
            ("cat", OneHotEncoder(categories=[categories[c] for c in spec["categorical"]], drop="first",
                                  handle_unknown="ignore", sparse_output=False), spec["categorical"]),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([
        ("features", FunctionTransformer(add_band_features, kw_args={"vehage": vehage, "bm": bm},
                                         validate=False)),
        ("encode", encode),
        ("model", PoissonRegressor(alpha=alpha, max_iter=5000, tol=1e-10)),
    ])


def _predicted_vs_actual(models: dict, test: pd.DataFrame) -> pd.DataFrame:
    masks = {
        "vehicle age 0": test["VehAge"] == 0,
        "vehicle age 1": test["VehAge"] == 1,
        "bonus-malus 50": test["BonusMalus"] == 50,
        "bonus-malus 51-59": test["BonusMalus"].between(51, 59),
        "bonus-malus 60": test["BonusMalus"] == 60,
    }
    rows = {}
    for label, mask in masks.items():
        sub = test[mask]
        rows[label] = {"policies": int(mask.sum()), "claims": int(sub["ClaimNb"].sum())}
        for name, model in models.items():
            rows[label][name] = np.nan if sub.empty else (
                (model.predict(sub[RAW_COLUMNS]) * sub["Exposure"]).sum() / sub["ClaimNb"].sum())
    return pd.DataFrame(rows).T


def compare(train: pd.DataFrame, test: pd.DataFrame, xgb_model) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = {
        "GLM": fit(build_banded_glm(), train, kind="glm"),
        "+ vehicle age split": fit(build_banded_glm(vehage=VEHAGE_SPLIT), train, kind="glm"),
        "+ bonus-malus split": fit(build_banded_glm(vehage=VEHAGE_SPLIT, bm=BM_SPLIT), train, kind="glm"),
        "XGBoost": xgb_model,
    }
    scores = pd.DataFrame({name: evaluate(m, test) for name, m in models.items()}).T[
        ["poisson_deviance", "gini", "calibration_error"]
    ].astype(float)

    first, last = scores.index[0], scores.index[-1]
    for column in ("poisson_deviance", "gini"):
        gap = scores.loc[last, column] - scores.loc[first, column]
        scores[f"{column}_gap_closed"] = (scores[column] - scores.loc[first, column]) / gap
    return scores, _predicted_vs_actual(models, test)


def run(splits_dir: str, model_dir: str, output_dir: str) -> None:
    train, _, test = read_splits(splits_dir)
    scores, checks = compare(train, test, joblib.load(Path(model_dir) / "model.joblib"))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "bands_scores.csv")
    checks.to_csv(out / "bands_predicted_vs_actual.csv")

    shown = scores.copy()
    for column in ("poisson_deviance_gap_closed", "gini_gap_closed"):
        shown[column] = (shown[column] * 100).round(1).astype(str) + "%"
    shown = shown.rename(columns={"poisson_deviance_gap_closed": "deviance gap closed",
                                  "gini_gap_closed": "Gini gap closed"})
    print("TEST SET  (lower deviance is better, higher Gini is better)\n")
    print(shown.round(4).to_string())
    print("\nPredicted claims / actual claims on the test set (1.00 is perfectly calibrated)\n")
    print(checks.round(2).to_string())
    print(f"\nSaved to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", default="data/processed")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()
    run(args.splits_dir, args.model_dir, args.output_dir)


if __name__ == "__main__":
    main()
