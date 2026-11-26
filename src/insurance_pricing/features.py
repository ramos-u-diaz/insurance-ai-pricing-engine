"""Single source of truth for feature engineering and encoding.

Train, evaluate, serve, and the Streamlit app should all import from here
so the logic cannot drift between copies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# ── Bins (copied from scripts/preprocess.py) ─────────────────────────────────
# pd.cut is right-inclusive: DrivAge 25 -> "18-25", VehAge 1 -> "New"
DRIV_AGE_BINS = [0, 25, 35, 50, 65, 100]
DRIV_AGE_LABELS = ["18-25", "26-35", "36-50", "51-65", "65+"]

VEH_AGE_BINS = [-1, 1, 5, 10, 20, 100]
VEH_AGE_LABELS = ["New", "1-5", "6-10", "11-20", "Old"]

HIGH_POWER_THRESHOLD = 9

# ── Column groups ────────────────────────────────────────────────────────────
# Raw inputs a caller (API, app, CSV) must supply
RAW_COLUMNS = [
    "DrivAge", "VehAge", "VehPower", "BonusMalus",
    "Area", "VehGas", "Density",
]

NUMERIC_FEATURES = [
    "DrivAge", "VehAge", "VehPower", "BonusMalus", "Density",
    "High_Power", "Log_Density",
]

# Fixed category lists: the encoder never has to "discover" them from data,
# so a single-row request encodes exactly like a 500k-row training set.
CATEGORIES = {
    "Area": ["A", "B", "C", "D", "E", "F"],
    "VehGas": ["Diesel", "Regular"],
    "DrivAge_Group": DRIV_AGE_LABELS,
    "VehAge_Group": VEH_AGE_LABELS,
}
CATEGORICAL_FEATURES = list(CATEGORIES)

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of raw policies with all engineered features added.

    Always derives the features from raw columns (never trusts caller-supplied
    derived values), so the app, API and training data cannot disagree.
    """
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["DrivAge_Group"] = pd.cut(
        out["DrivAge"], bins=DRIV_AGE_BINS, labels=DRIV_AGE_LABELS
    ).astype(object)
    out["VehAge_Group"] = pd.cut(
        out["VehAge"], bins=VEH_AGE_BINS, labels=VEH_AGE_LABELS
    ).astype(object)
    out["High_Power"] = (out["VehPower"] >= HIGH_POWER_THRESHOLD).astype(int)
    out["Log_Density"] = np.log1p(out["Density"])
    return out


def build_preprocessor() -> ColumnTransformer:
    """Encoder to be saved *inside* the model pipeline.

    Unknown categories encode as all zeros instead of crashing or silently
    shifting columns.
    """
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORIES[c] for c in CATEGORICAL_FEATURES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
