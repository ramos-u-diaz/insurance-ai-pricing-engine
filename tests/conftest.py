"""Shared test fixtures: a small synthetic stand-in for freMTPL2freq.csv."""
import numpy as np
import pandas as pd
import pytest


def make_raw(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Synthetic policies with the same columns as freMTPL2freq.

    Claim rates depend strongly on Area and BonusMalus, so a working model
    must be able to tell those apart.
    """
    rng = np.random.default_rng(seed)
    area = rng.choice(list("ABCDEF"), n)
    bonus = rng.integers(50, 150, n)
    exposure = rng.uniform(0.1, 1.0, n)

    area_effect = {a: 0.02 + 0.06 * i for i, a in enumerate("ABCDEF")}
    rate = np.array([area_effect[a] for a in area]) + (bonus - 50) / 1000
    claims = rng.poisson(rate * exposure)

    return pd.DataFrame({
        "IDpol": np.arange(n),
        "ClaimNb": claims,
        "Exposure": exposure,
        "Area": area,
        "VehPower": rng.integers(4, 15, n),
        "VehAge": rng.integers(0, 25, n),
        "DrivAge": rng.integers(18, 90, n),
        "BonusMalus": bonus,
        "VehBrand": rng.choice(["B1", "B2", "B3"], n),
        "VehGas": rng.choice(["Regular", "Diesel"], n),
        "Density": rng.integers(1, 20000, n),
        "Region": rng.choice(["R1", "R2"], n),
    })


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def raw_csv(tmp_path_factory, raw_df) -> str:
    path = tmp_path_factory.mktemp("data") / "freMTPL2freq.csv"
    raw_df.to_csv(path, index=False)
    return str(path)
