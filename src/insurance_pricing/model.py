"""One sklearn Pipeline: raw policy columns in, expected frequency out.

Feature engineering + encoding + XGBoost are saved together as a single
object, so training, evaluation and serving cannot drift apart.
"""
from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from insurance_pricing.features import add_features, build_preprocessor

# Same hyperparameters as the original notebook / scripts/train.py
DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}


def build_pipeline(**overrides) -> Pipeline:
    params = {**DEFAULT_PARAMS, **overrides}
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_features, validate=False)),
            ("encode", build_preprocessor()),
            ("model", XGBRegressor(**params)),
        ]
    )
