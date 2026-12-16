"""What the XGBoost model has learned for each rating factor, as relativities.

Partial dependence by level: take a sample of real policies, force one factor to a level
(everything else stays as it is), predict, and average. Dividing by the base level's average
gives a number you can put next to the GLM relativity.

    python -m insurance_pricing.partial_dependence --model-dir models --data data/processed/train/train.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from insurance_pricing.features import (
    BONUS_MALUS_BINS,
    BONUS_MALUS_LABELS,
    CATEGORIES,
    DRIV_AGE_BINS,
    DRIV_AGE_LABELS,
    RAW_COLUMNS,
    VEH_AGE_BINS,
    VEH_AGE_LABELS,
    add_features,
)

# Banded factors are built from a raw column the tree model sees as a number
BANDED = {
    "DrivAge_Group": ("DrivAge", DRIV_AGE_BINS, DRIV_AGE_LABELS),
    "VehAge_Group": ("VehAge", VEH_AGE_BINS, VEH_AGE_LABELS),
    "BonusMalus_Group": ("BonusMalus", BONUS_MALUS_BINS, BONUS_MALUS_LABELS),
}
DIRECT = ["Area", "VehGas"]  # the model sees these as categories already


def _weighted_mean_prediction(pipeline, frame: pd.DataFrame, weights: np.ndarray) -> float:
    return float(np.average(pipeline.predict(frame[RAW_COLUMNS]), weights=weights))


def xgb_relativities(pipeline, df: pd.DataFrame, base_levels: dict, n_background: int = 20000,
                     seed: int = 0) -> pd.DataFrame:
    """Partial dependence by level, as a ratio to each factor's base level.

    For a banded factor (e.g. DrivAge_Group), the raw column (DrivAge) is replaced by values
    drawn from policies that really sit in that band, so the model sees realistic ages.
    """
    rng = np.random.default_rng(seed)
    background = df.sample(min(n_background, len(df)), random_state=seed).reset_index(drop=True)
    weights = background["Exposure"].to_numpy()
    featured = add_features(df)

    rows = []
    for factor, levels in CATEGORIES.items():
        if factor in DIRECT:
            averages = {}
            for level in levels:
                forced = background.copy()
                forced[factor] = level
                averages[level] = _weighted_mean_prediction(pipeline, forced, weights)
        else:
            raw_column = BANDED[factor][0]
            averages = {}
            for level in levels:
                in_band = featured[featured[factor] == level]
                if in_band.empty:
                    averages[level] = np.nan
                    continue
                values = rng.choice(in_band[raw_column].to_numpy(), size=len(background),
                                    p=(in_band["Exposure"] / in_band["Exposure"].sum()).to_numpy())
                forced = background.copy()
                forced[raw_column] = values
                averages[level] = _weighted_mean_prediction(pipeline, forced, weights)
        reference = averages[base_levels[factor]]
        for level in levels:
            rows.append({"factor": factor, "level": level, "xgb_frequency": averages[level],
                         "xgb_relativity": averages[level] / reference})
    return pd.DataFrame(rows)


def run(model_dir: str, data_csv: str, output_dir: str) -> pd.DataFrame:
    from insurance_pricing.relativities import glm_relativities

    df = pd.read_csv(data_csv)
    glm = joblib.load(Path(model_dir) / "glm.joblib")
    xgb = joblib.load(Path(model_dir) / "model.joblib")

    table, base = glm_relativities(glm, df)
    xgb_table = xgb_relativities(xgb, df, base["base_levels"])
    merged = table.merge(xgb_table, on=["factor", "level"], how="left")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out / "glm_vs_xgb.csv", index=False)

    show = merged.dropna(subset=["xgb_relativity"])[
        ["factor", "level", "exposure_share", "one_way_relativity", "glm_relativity", "xgb_relativity"]
    ].copy()
    show["xgb_minus_glm"] = show["xgb_relativity"] / show["glm_relativity"] - 1
    show["exposure_share"] = (show["exposure_share"] * 100).round(1)
    print(show.round(3).to_string(index=False))
    print(f"\nSaved to {out / 'glm_vs_xgb.csv'}")

    try:
        from insurance_pricing.plots import plot_relativities

        print(f"Chart saved to {plot_relativities(merged, base, out / 'glm_vs_xgb.png')}")
    except ImportError:
        print('No chart drawn: install matplotlib with  pip install -e ".[analysis]"')

    (out / "glm_vs_xgb_base.json").write_text(json.dumps(base, indent=2, default=str))
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--data", default="data/processed/train/train.csv")
    parser.add_argument("--output-dir", default="analysis")
    args = parser.parse_args()
    run(args.model_dir, args.data, args.output_dir)


if __name__ == "__main__":
    main()
