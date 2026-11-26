"""Load the raw freMTPL2freq data, build the target, and split it.

Mirrors scripts/preprocess.py so results are comparable to the original
baseline. ClaimNb and Exposure are kept in the frame (the old script dropped
them) because Poisson loss, exposure weights and Gini need them later.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Frequency"
SEED = 42


def load_raw(path: str) -> pd.DataFrame:
    """Read the raw CSV and add the Frequency target."""
    df = pd.read_csv(path)
    return add_target(df)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Frequency = ClaimNb / Exposure, clipped at the 99th percentile."""
    out = df.copy()
    freq = out["ClaimNb"] / out["Exposure"]
    out[TARGET] = freq.clip(upper=freq.quantile(0.99))
    return out


def split(df: pd.DataFrame, seed: int = SEED):
    """Stratified train / val / test split (about 68% / 17% / 15%).

    Stratified on whether the policy had a claim, same as the original script.
    """
    has_claim = (df["ClaimNb"] > 0).astype(int)

    temp, test = train_test_split(
        df, test_size=0.15, random_state=seed, stratify=has_claim
    )
    train, val = train_test_split(
        temp, test_size=0.20, random_state=seed,
        stratify=(temp["ClaimNb"] > 0).astype(int),
    )
    return train, val, test
