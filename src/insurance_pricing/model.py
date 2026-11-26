"""One sklearn Pipeline: raw policy columns in, expected frequency out.

Feature engineering + encoding + XGBoost are saved together as a single
object, so training, evaluation and serving cannot drift apart.

Two flavors:
  * "poisson"  - production model. Target is claims per year, weighted by
                 exposure, with a Poisson objective (predictions always > 0).
  * "baseline" - the original squared-error model on the clipped target,
                 kept only so we can show the before/after comparison.
"""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from insurance_pricing.data import TARGET
from insurance_pricing.features import RAW_COLUMNS, add_features, build_preprocessor

# Same hyperparameters as the original notebook / scripts/train.py
DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

OBJECTIVES = {
    "poisson": "count:poisson",
    "baseline": "reg:squarederror",
}


def build_pipeline(kind: str = "poisson", **overrides) -> Pipeline:
    if kind not in OBJECTIVES:
        raise ValueError(f"kind must be one of {list(OBJECTIVES)}, got {kind!r}")
    params = {**DEFAULT_PARAMS, "objective": OBJECTIVES[kind], **overrides}
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_features, validate=False)),
            ("encode", build_preprocessor()),
            ("model", XGBRegressor(**params)),
        ]
    )


def fit(pipeline: Pipeline, df: pd.DataFrame, kind: str = "poisson") -> Pipeline:
    """Fit on a frame that has the raw columns plus ClaimNb, Exposure, Frequency."""
    X = df[RAW_COLUMNS]
    if kind == "poisson":
        # claims per year, each policy weighted by how long it was insured
        pipeline.fit(
            X, df["ClaimNb"] / df["Exposure"], model__sample_weight=df["Exposure"]
        )
    else:
        pipeline.fit(X, df[TARGET])
    return pipeline
