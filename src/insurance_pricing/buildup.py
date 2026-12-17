"""Build-up table: how one factor's relativity changes as other factors enter the GLM.

Step 1 is the factor alone (identical to the one-way numbers). Each next step adds one more
factor. The drop between two steps is how much that added factor was mixed into the first one.
The last step matches the full GLM.

    python -m insurance_pricing.buildup --data data/processed/train/train.csv --factor DrivAge_Group
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from insurance_pricing.features import CATEGORIES, FEATURE_SETS, add_features

DEFAULT_ORDER = ["BonusMalus_Group", "DrivAge_Group", "VehAge_Group", "Area", "VehGas", "VehPower"]


def _base_level(data: pd.DataFrame, factor: str) -> str:
    """The level with the most exposure, same convention as the relativities table."""
    return data.groupby(factor)["Exposure"].sum().idxmax()


def _fit(data: pd.DataFrame, factors: list[str]) -> tuple[PoissonRegressor, list[str]]:
    columns, names = [], []
    for factor in factors:
        if factor in FEATURE_SETS["glm"]["numeric"]:
            columns.append(data[factor].to_numpy(dtype=float))
            names.append(factor)
            continue
        base = _base_level(data, factor)
        for level in CATEGORIES[factor]:
            if level == base or not (data[factor] == level).any():
                continue
            columns.append((data[factor] == level).to_numpy(dtype=float))
            names.append(f"{factor}={level}")
    model = PoissonRegressor(alpha=0.0, max_iter=5000, tol=1e-10)  # tight: default tol stops early
    model.fit(np.column_stack(columns), data["ClaimNb"] / data["Exposure"],
              sample_weight=data["Exposure"])
    return model, names


def buildup(df: pd.DataFrame, factor: str = "DrivAge_Group", order: list[str] | None = None) -> pd.DataFrame:
    """Relativities of `factor` as other factors are added one at a time."""
    data = add_features(df)
    order = [f for f in (order or DEFAULT_ORDER) if f != factor]
    base = _base_level(data, factor)
    levels = [lvl for lvl in CATEGORIES[factor] if (data[factor] == lvl).any()]

    result = pd.DataFrame({"level": levels}).set_index("level")
    steps = [("alone", [factor])]
    for i, added in enumerate(order, start=1):
        steps.append((f"+ {added.replace('_Group', '')}", [factor, *order[:i]]))

    for label, factors in steps:
        model, names = _fit(data, factors)
        coef = dict(zip(names, model.coef_, strict=True))
        result[label] = [np.exp(coef.get(f"{factor}={lvl}", 0.0)) for lvl in levels]
    result.loc[base] = 1.0
    return result.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/processed/train/train.csv")
    parser.add_argument("--factor", default="DrivAge_Group", choices=list(CATEGORIES))
    parser.add_argument("--order", nargs="*", help="factors to add, in order")
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()

    table = buildup(pd.read_csv(args.data), args.factor, args.order)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"buildup_{args.factor}.csv"
    table.to_csv(path, index=False)
    print(f"Relativity of {args.factor}, as factors are added to the GLM (base level = 1.0)\n")
    print(table.round(3).to_string(index=False))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
