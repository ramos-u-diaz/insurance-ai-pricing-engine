"""Variable importance: which inputs does each model actually lean on?

Two views, both on the test split and both grouped into six business-level variables
(so "Density", "Log_Density" and "Area", which carry the same information, count as one):

  SHAP         XGBoost's own explanation. Every prediction is split into one contribution per
               feature, in log-frequency units (exp(0.2) = +22%). Importance is the average
               absolute contribution. XGBoost computes this itself, no extra package needed.
  Permutation  scramble one variable in the test data and see how much worse the model scores
               (Poisson deviance). Works for any model, so it also covers the GLM.

    python -m insurance_pricing.importance --splits-dir data/processed --model-dir models
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost

from insurance_pricing import metrics
from insurance_pricing.data import read_split
from insurance_pricing.features import FEATURE_SETS, RAW_COLUMNS

# business variable -> model features that carry it (for SHAP)
CONCEPT_FEATURES = {
    "Driver age": ["DrivAge", "DrivAge_Group"],
    "Vehicle age": ["VehAge", "VehAge_Group"],
    "Bonus-malus": ["BonusMalus"],
    "Vehicle power": ["VehPower", "High_Power"],
    "Density / area": ["Density", "Log_Density", "Area"],
    "Fuel type": ["VehGas"],
}
# business variable -> raw input columns to scramble (for permutation)
CONCEPT_RAW = {
    "Driver age": ["DrivAge"],
    "Vehicle age": ["VehAge"],
    "Bonus-malus": ["BonusMalus"],
    "Vehicle power": ["VehPower"],
    "Density / area": ["Density", "Area"],  # scrambled together, they are one piece of information
    "Fuel type": ["VehGas"],
}


def feature_of(column: str) -> str:
    """Map an encoded column ("Area_C", "DrivAge") back to the feature it came from."""
    spec = FEATURE_SETS["tree"]
    if column in spec["numeric"]:
        return column
    for name in sorted(spec["categorical"], key=len, reverse=True):
        if column.startswith(name + "_"):
            return name
    raise ValueError(f"cannot map encoded column {column!r} to a feature")


def shap_contributions(pipeline, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """SHAP values for a fitted XGBoost pipeline, one column per encoded feature.

    Returns (contributions, bias). The model works in log space, so for every policy
    exp(row sum + bias) equals the model's predicted frequency.
    """
    encoded = pipeline[:-1].transform(df[RAW_COLUMNS])
    booster = pipeline.named_steps["model"].get_booster()
    raw = booster.predict(xgboost.DMatrix(encoded), pred_contribs=True)
    return pd.DataFrame(raw[:, :-1], columns=encoded.columns, index=df.index), raw[:, -1]


def shap_importance(pipeline, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Exposure-weighted mean |SHAP|, by encoded feature group and by business variable."""
    contributions, _ = shap_contributions(pipeline, df)
    by_feature = contributions.T.groupby(feature_of).sum().T  # one-hot columns of a feature add up
    weights = df["Exposure"].to_numpy()
    feature_level = by_feature.abs().mul(weights, axis=0).sum() / weights.sum()

    concept_level = {}
    for concept, features in CONCEPT_FEATURES.items():
        # sum the signed contributions first: correlated features cancel or reinforce as one
        concept_level[concept] = float(np.average(by_feature[features].sum(axis=1).abs(), weights=weights))
    return feature_level.sort_values(ascending=False), pd.Series(concept_level).sort_values(ascending=False)


def permutation_importance(pipeline, df: pd.DataFrame, repeats: int = 3, seed: int = 0) -> pd.Series:
    """Increase in test deviance when one business variable is scrambled (bigger = leaned on more)."""
    rng = np.random.default_rng(seed)
    claims, expo = df["ClaimNb"], df["Exposure"]
    base = metrics.poisson_deviance(claims, pipeline.predict(df[RAW_COLUMNS]), expo)
    result = {}
    for concept, columns in CONCEPT_RAW.items():
        increases = []
        for _ in range(repeats):
            shuffled = df[RAW_COLUMNS].copy()
            order = rng.permutation(len(df))
            for column in columns:  # same row order for each, so Density and Area stay consistent
                shuffled[column] = df[column].to_numpy()[order]
            increases.append(metrics.poisson_deviance(claims, pipeline.predict(shuffled), expo) - base)
        result[concept] = float(np.mean(increases))
    return pd.Series(result)


def compare(test: pd.DataFrame, glm, xgb) -> tuple[pd.DataFrame, pd.Series]:
    shap_features, shap_concepts = shap_importance(xgb, test)
    table = pd.DataFrame({
        "shap_mean_abs": shap_concepts,
        "shap_share_%": 100 * shap_concepts / shap_concepts.sum(),
        "perm_xgb": permutation_importance(xgb, test),
        "perm_glm": permutation_importance(glm, test),
    }).sort_values("shap_mean_abs", ascending=False)
    table.index.name = "variable"
    return table, shap_features


def run(splits_dir: str, model_dir: str, output_dir: str) -> pd.DataFrame:
    test = read_split(splits_dir, "test")
    glm = joblib.load(Path(model_dir) / "glm.joblib")
    xgb = joblib.load(Path(model_dir) / "model.joblib")
    table, features = compare(test, glm, xgb)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "importance.csv")
    features.rename("shap_mean_abs").to_csv(out / "importance_features.csv")

    print("IMPORTANCE BY VARIABLE (test set)\n")
    print("shap_mean_abs : typical size of the variable's effect in XGBoost, in log-frequency units")
    print("perm_*        : how much the deviance gets worse when the variable is scrambled\n")
    print(table.round(4).to_string())
    print("\nSHAP BY INDIVIDUAL FEATURE (XGBoost)\n")
    print(features.round(4).to_string())

    try:
        from insurance_pricing.plots import plot_importance

        print(f"\nChart saved to {plot_importance(table, out / 'importance.png')}")
    except ImportError:
        print('\nNo chart drawn: install matplotlib with  pip install -e ".[analysis]"')
    print(f"Saved to {out}")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", default="data/processed")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()
    run(args.splits_dir, args.model_dir, args.output_dir)


if __name__ == "__main__":
    main()
