"""Load the raw freMTPL2freq data, validate it, build the target, and split it.

Mirrors the original preprocessing so results are comparable to the first
version. ClaimNb and Exposure are kept in the frame (the old script dropped
them) because Poisson loss, exposure weights and Gini need them.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

TARGET = "Frequency"
SEED = 42
SPLIT_NAMES = ("train", "val", "test")

# ── Data validation rules ────────────────────────────────────────────────────
REQUIRED_COLUMNS = [
    "ClaimNb", "Exposure", "Area", "VehPower", "VehAge",
    "DrivAge", "BonusMalus", "VehGas", "Density",
]
NUMERIC_COLUMNS = ["ClaimNb", "Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
VALID_CATEGORIES = {"Area": list("ABCDEF"), "VehGas": ["Regular", "Diesel"]}
# Same ranges the API accepts; outside these is suspicious but not fatal
EXPECTED_RANGES = {
    "DrivAge": (18, 100), "VehAge": (0, 100), "VehPower": (4, 15),
    "BonusMalus": (50, 230), "Density": (1, 30000),
}


def validate_raw(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Check the raw data. Returns (errors, warnings); errors should stop the run."""
    if df.empty:
        return ["the data has no rows"], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"], []

    errors: list[str] = []
    warnings: list[str] = []

    nulls = df[REQUIRED_COLUMNS].isna().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        errors.append(f"null values: {nulls.to_dict()}")

    non_numeric = [c for c in NUMERIC_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        errors.append(f"columns that should be numeric are not: {non_numeric}")
        return errors, warnings  # range checks below need numbers

    if (df["Exposure"] <= 0).any():
        errors.append(f"{int((df['Exposure'] <= 0).sum())} rows have Exposure <= 0")
    if (df["ClaimNb"] < 0).any():
        errors.append(f"{int((df['ClaimNb'] < 0).sum())} rows have negative ClaimNb")

    for col, allowed in VALID_CATEGORIES.items():
        unknown = sorted(set(df[col].dropna().unique()) - set(allowed))
        if unknown:
            errors.append(f"{col} has unexpected values {unknown[:5]} (expected {allowed})")

    for col, (low, high) in EXPECTED_RANGES.items():
        outside = int(((df[col] < low) | (df[col] > high)).sum())
        if outside:
            warnings.append(f"{col}: {outside} rows outside the expected range {low}-{high}")
    if "IDpol" in df.columns and df["IDpol"].duplicated().any():
        warnings.append(f"IDpol has {int(df['IDpol'].duplicated().sum())} duplicate ids")
    return errors, warnings


def load_raw(path: str | Path, validate: bool = True) -> pd.DataFrame:
    """Read the raw CSV, validate it, and add the Frequency target."""
    df = pd.read_csv(path)
    if validate:
        errors, warnings = validate_raw(df)
        for message in warnings:
            logger.warning("Data check: %s", message)
        if errors:
            raise ValueError("Raw data failed validation: " + "; ".join(errors))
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


# ── Split folders: <dir>/train/train.csv, <dir>/val/val.csv, <dir>/test/test.csv ──
def write_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    for name, part in splits.items():
        folder = Path(out_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        part.to_csv(folder / f"{name}.csv", index=False)


def read_split(splits_dir: str | Path, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(splits_dir) / name / f"{name}.csv")


def read_splits(splits_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, val, test = (read_split(splits_dir, name) for name in SPLIT_NAMES)
    return train, val, test
