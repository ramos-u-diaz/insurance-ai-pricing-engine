"""Where does XGBoost beat the GLM?

For every policy in the test set, the "gain" is how much less error XGBoost makes than the GLM
(difference in Poisson deviance, weighted by exposure). Gains are then totalled by segment.

  gain_share  share of XGBoost's total advantage that comes from this segment
  gain_index  gain_share / exposure_share: above 1 means XGBoost wins here more than its size
              would suggest. A segment can have a high index and still be noise if it is small.

    python -m insurance_pricing.segments --splits-dir data/processed --model-dir models
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from insurance_pricing.data import read_split
from insurance_pricing.features import CATEGORIES, RAW_COLUMNS, add_features

GLM_FACTORS = ["Area", "VehGas", "DrivAge_Group", "VehAge_Group", "BonusMalus_Group"]

# Finer cuts than the GLM's bands, to see whether the gain sits inside a band
FINE_BINS = {
    "DrivAge (fine)": ("DrivAge", [0, 20, 25, 30, 40, 50, 60, 70, 100]),
    "VehAge (fine)": ("VehAge", [-1, 0, 1, 2, 3, 5, 8, 10, 15, 20, 100]),
    "BonusMalus (fine)": ("BonusMalus", [49, 50, 55, 60, 70, 80, 90, 100, 110, 120, 150, 230]),
    "VehPower": ("VehPower", [0, 5, 6, 7, 8, 9, 10, 11, 100]),
}


def unit_deviance(rate, pred) -> np.ndarray:
    """Poisson deviance of one policy's claim rate (y log(y/mu) - (y - mu), times 2)."""
    rate, pred = np.asarray(rate, dtype=float), np.clip(np.asarray(pred, dtype=float), 1e-6, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(rate > 0, rate * np.log(rate / pred), 0.0)
    return 2 * (term - (rate - pred))


def segment_table(test: pd.DataFrame, glm, xgb) -> tuple[pd.DataFrame, float]:
    """One row per segment. Also returns XGBoost's total advantage per policy-year."""
    featured = add_features(test)
    expo = test["Exposure"].to_numpy()
    rate = (test["ClaimNb"] / test["Exposure"]).to_numpy()
    p_glm = glm.predict(test[RAW_COLUMNS])
    p_xgb = xgb.predict(test[RAW_COLUMNS])

    featured["_gain"] = expo * (unit_deviance(rate, p_glm) - unit_deviance(rate, p_xgb))
    featured["_glm"] = expo * p_glm
    featured["_xgb"] = expo * p_xgb
    total_gain = featured["_gain"].sum()

    groupings = {name: pd.Categorical(featured[name], categories=CATEGORIES[name]) for name in GLM_FACTORS}
    for name, (column, bins) in FINE_BINS.items():
        groupings[name] = pd.cut(featured[column], bins=bins)
    groupings["Density (deciles)"] = pd.qcut(featured["Density"], 10, duplicates="drop")

    pieces = []
    for factor, key in groupings.items():
        g = featured.groupby(key, observed=True).agg(
            exposure=("Exposure", "sum"), claims=("ClaimNb", "sum"),
            gain=("_gain", "sum"), glm=("_glm", "sum"), xgb=("_xgb", "sum"))
        g.index.name = "segment"
        g = g.reset_index().assign(factor=factor)
        g["segment"] = g["segment"].astype(str)
        pieces.append(g)
    table = pd.concat(pieces, ignore_index=True)

    table["exposure_share"] = table["exposure"] / featured["Exposure"].sum()
    table["gain_share"] = table["gain"] / total_gain
    table["gain_index"] = table["gain_share"] / table["exposure_share"]
    table["glm_pred_vs_actual"] = table["glm"] / table["claims"].replace(0, np.nan)
    table["xgb_pred_vs_actual"] = table["xgb"] / table["claims"].replace(0, np.nan)
    columns = ["factor", "segment", "exposure_share", "claims", "gain_share", "gain_index",
               "glm_pred_vs_actual", "xgb_pred_vs_actual"]
    return table[columns], float(total_gain / featured["Exposure"].sum())


def run(splits_dir: str, model_dir: str, output_dir: str) -> pd.DataFrame:
    test = read_split(splits_dir, "test")
    glm = joblib.load(Path(model_dir) / "glm.joblib")
    xgb = joblib.load(Path(model_dir) / "model.joblib")
    table, per_year = segment_table(test, glm, xgb)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "segment_gain.csv", index=False)

    show = table.copy()
    show["exposure_share"] = (show["exposure_share"] * 100).round(1)
    show["gain_share"] = (show["gain_share"] * 100).round(1)
    show = show.rename(columns={"exposure_share": "expo_%", "gain_share": "gain_%",
                                "glm_pred_vs_actual": "glm_P/A", "xgb_pred_vs_actual": "xgb_P/A"})
    print(f"XGBoost's total advantage on the test set: {per_year:.4f} deviance per policy-year\n")
    print("(gain_% = share of that advantage; gain_index above 1 = wins here more than its size;")
    print(" P/A = predicted claims / actual claims, 1.00 is perfectly calibrated)\n")
    for factor, part in show.groupby("factor", sort=False):
        print(part.drop(columns=["factor"]).round(2).to_string(index=False))
        print()
    print(f"Saved to {out / 'segment_gain.csv'}")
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
