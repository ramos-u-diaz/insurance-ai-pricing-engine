"""One sklearn Pipeline: raw policy columns in, expected frequency out.

Feature engineering + encoding + model are saved together as a single
object, so training, evaluation and serving cannot drift apart.

Three flavors, all predicting claims per year:
  * "poisson"  - XGBoost, Poisson objective, weighted by exposure (production)
  * "glm"      - classic Poisson GLM rating plan, weighted by exposure
  * "baseline" - the original squared-error XGBoost on the clipped target,
                 kept only for the before/after comparison.

For the two Poisson models the target is claims per year (ClaimNb / Exposure)
and each policy is weighted by its exposure. This is mathematically the same
as modeling ClaimNb with a log(Exposure) offset.
"""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from insurance_pricing.data import TARGET
from insurance_pricing.features import RAW_COLUMNS, add_features, build_preprocessor

# Same hyperparameters as the original notebook / scripts/train.py
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

KINDS = ("poisson", "glm", "baseline")


def _final_step(kind: str, overrides: dict):
    if kind == "poisson":
        return XGBRegressor(**{**XGB_PARAMS, "objective": "count:poisson", **overrides})
    if kind == "baseline":
        return XGBRegressor(**{**XGB_PARAMS, "objective": "reg:squarederror", **overrides})
    # alpha=0: no regularization, so this is a classic GLM (sklearn defaults to alpha=1)
    return PoissonRegressor(**{"alpha": 0.0, "max_iter": 1000, **overrides})


def build_pipeline(kind: str = "poisson", **overrides) -> Pipeline:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}, got {kind!r}")
    feature_set = "glm" if kind == "glm" else "tree"
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_features, validate=False)),
            ("encode", build_preprocessor(feature_set)),
            ("model", _final_step(kind, overrides)),
        ]
    )


def fit(pipeline: Pipeline, df: pd.DataFrame, kind: str = "poisson") -> Pipeline:
    """Fit on a frame that has the raw columns plus ClaimNb, Exposure, Frequency."""
    X = df[RAW_COLUMNS]
    if kind in ("poisson", "glm"):
        # claims per year, each policy weighted by how long it was insured
        pipeline.fit(
            X, df["ClaimNb"] / df["Exposure"], model__sample_weight=df["Exposure"]
        )
    else:
        pipeline.fit(X, df[TARGET])
    return pipeline
