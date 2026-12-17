"""Does adding an age x bonus-malus interaction to the GLM close part of the gap to XGBoost?

Fits two GLMs on the train split (the current rating plan, and the same plan with an
age x bonus-malus term), scores both and XGBoost on the test split, and compares how each
one prices the age and bonus-malus levels.

    python -m insurance_pricing.interaction --splits-dir data/processed --model-dir models
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from insurance_pricing.data import read_splits
from insurance_pricing.features import (
    CATEGORIES,
    DRIV_AGE_LABELS,
    FEATURE_SETS,
    add_features,
)
from insurance_pricing.model import fit
from insurance_pricing.partial_dependence import xgb_relativities
from insurance_pricing.train import evaluate

# Bonus-malus collapsed to three bands, so each age x bonus-malus cell has enough policies
BM_BAND = {
    "50-59": "low",
    "60-69": "mid", "70-79": "mid", "80-89": "mid", "90-99": "mid",
    "100-119": "high", "120-149": "high", "150+": "high",
}
BM_BANDS = ["low", "mid", "high"]
CELLS = [f"{age} | {bm}" for age in DRIV_AGE_LABELS for bm in BM_BANDS]


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_features(df)
    out["Age_x_BM"] = out["DrivAge_Group"] + " | " + out["BonusMalus_Group"].map(BM_BAND)
    return out


def build_glm(interaction: bool, alpha: float = 1e-6) -> Pipeline:
    """The current GLM, optionally with one extra coefficient per age x bonus-malus cell.

    Both versions use the same tiny ridge and a tight tolerance, so the only difference
    between them is the interaction.
    """
    spec = FEATURE_SETS["glm"]
    transformers = [
        ("num", "passthrough", spec["numeric"]),
        ("cat", OneHotEncoder(categories=[CATEGORIES[c] for c in spec["categorical"]], drop="first",
                              handle_unknown="ignore", sparse_output=False), spec["categorical"]),
    ]
    if interaction:
        transformers.append(("cells", OneHotEncoder(categories=[CELLS], handle_unknown="ignore",
                                                    sparse_output=False), ["Age_x_BM"]))
    encode = ColumnTransformer(transformers, verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([
        ("features", FunctionTransformer(add_interaction_features, validate=False)),
        ("encode", encode),
        ("model", PoissonRegressor(alpha=alpha, max_iter=5000, tol=1e-10)),
    ])


def _base_levels(df: pd.DataFrame) -> dict:
    data = add_features(df)
    return {f: data.groupby(f)["Exposure"].sum().idxmax() for f in CATEGORIES}


def compare(train: pd.DataFrame, test: pd.DataFrame, xgb_model) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = {
        "GLM": fit(build_glm(interaction=False), train, kind="glm"),
        "GLM + age x bonus-malus": fit(build_glm(interaction=True), train, kind="glm"),
        "XGBoost": xgb_model,
    }
    scores = pd.DataFrame({name: evaluate(m, test) for name, m in models.items()}).T[
        ["poisson_deviance", "gini", "calibration_error"]
    ]

    base = _base_levels(train)
    pieces = []
    for name, model in models.items():
        table = xgb_relativities(model, train, base)
        pieces.append(table.set_index(["factor", "level"])["xgb_relativity"].rename(name))
    relativities = pd.concat(pieces, axis=1).reset_index()
    return scores, relativities


def run(splits_dir: str, model_dir: str, output_dir: str) -> None:
    train, _, test = read_splits(splits_dir)
    xgb_model = joblib.load(Path(model_dir) / "model.joblib")
    scores, relativities = compare(train, test, xgb_model)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "interaction_scores.csv")
    relativities.to_csv(out / "interaction_relativities.csv", index=False)

    print("TEST SET  (lower deviance is better, higher Gini is better)\n")
    print(scores.round(4).to_string())
    print("\nWhat each model charges, relative to the base level (partial dependence)\n")
    focus = relativities[relativities["factor"].isin(["DrivAge_Group", "BonusMalus_Group"])]
    print(focus.round(3).to_string(index=False))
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
