"""GLM relativities: the rating plan hiding inside the Poisson GLM.

    python -m insurance_pricing.relativities --model-dir models \
        --data data/processed/train/train.csv --output-dir analysis

For each rating factor (Area, fuel type, driver age band, ...) this reports:

    exposure_share      how much of the book sits in the level
    observed_freq       claims per year in the level, ignoring everything else (one-way)
    one_way_relativity  observed_freq relative to the base level
    glm_relativity      the same, after adjusting for all the other factors
    ci_low, ci_high     95% confidence interval for the GLM relativity

The base level of each factor is the one with the most exposure, which is the usual
convention: a relativity of 1.10 reads as "10% more claims than the biggest group".
The GLM uses a log link, so a relativity is exp(coefficient difference).

Standard errors come from the Fisher information of the Poisson model,
(Z' W Z)^-1 with W = exposure * fitted rate, because sklearn does not provide them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from insurance_pricing.evaluate import extract_if_needed
from insurance_pricing.features import CATEGORIES, FEATURE_SETS, RAW_COLUMNS

Z95 = 1.959964  # 95% two-sided normal quantile


def glm_relativities(pipeline, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Relativity table and base-rate info for a fitted GLM pipeline.

    `df` is the data the GLM was fitted on (needs the raw columns plus ClaimNb and Exposure).
    """
    spec = FEATURE_SETS["glm"]
    features = pipeline.named_steps["features"].transform(df[RAW_COLUMNS])
    encoded = pipeline.named_steps["encode"].transform(features)
    model = pipeline.named_steps["model"]

    columns = list(encoded.columns)
    coef = dict(zip(columns, model.coef_, strict=True))
    exposure = df["Exposure"].to_numpy(dtype=float)
    fitted = model.predict(encoded)

    # Fisher information for [intercept, coefficients], then covariance of the estimates
    design = np.column_stack([np.ones(len(encoded)), encoded.to_numpy(dtype=float)])
    information = (design.T * (exposure * fitted)) @ design
    covariance = np.linalg.pinv(information)
    position = {name: i + 1 for i, name in enumerate(columns)}  # 0 is the intercept

    rows = []
    base_levels = {}
    log_base_rate = float(model.intercept_)
    for factor in spec["categorical"]:
        levels = CATEGORIES[factor]
        dropped = levels[0]  # drop_first: its coefficient is 0 by construction

        def beta(level, factor=factor, dropped=dropped):
            return 0.0 if level == dropped else coef[f"{factor}_{level}"]

        stats = (
            df.assign(_level=features[factor].to_numpy())
            .groupby("_level", observed=False)
            .agg(policies=("Exposure", "size"), exposure=("Exposure", "sum"), claims=("ClaimNb", "sum"))
            .reindex(levels)
            .fillna(0.0)
        )
        base = stats["exposure"].idxmax()
        base_levels[factor] = base
        log_base_rate += beta(base)
        base_freq = stats.loc[base, "claims"] / stats.loc[base, "exposure"]

        for level in levels:
            contrast = np.zeros(len(covariance))
            if level != dropped:
                contrast[position[f"{factor}_{level}"]] += 1.0
            if base != dropped:
                contrast[position[f"{factor}_{base}"]] -= 1.0
            diff = beta(level) - beta(base)
            se = float(np.sqrt(max(contrast @ covariance @ contrast, 0.0)))
            observed = stats.loc[level, "claims"] / stats.loc[level, "exposure"] \
                if stats.loc[level, "exposure"] > 0 else np.nan
            rows.append({
                "factor": factor,
                "level": level,
                "is_base": level == base,
                "policies": int(stats.loc[level, "policies"]),
                "exposure": float(stats.loc[level, "exposure"]),
                "exposure_share": float(stats.loc[level, "exposure"] / stats["exposure"].sum()),
                "claims": float(stats.loc[level, "claims"]),
                "observed_freq": float(observed),
                "one_way_relativity": float(observed / base_freq),
                "glm_relativity": float(np.exp(diff)),
                "ci_low": float(np.exp(diff - Z95 * se)),
                "ci_high": float(np.exp(diff + Z95 * se)),
            })

    # Numeric factors: one relativity per unit
    for name in spec["numeric"]:
        se = float(np.sqrt(max(covariance[position[name], position[name]], 0.0)))
        rows.append({
            "factor": name, "level": "per +1 unit", "is_base": False,
            "policies": len(df), "exposure": float(exposure.sum()), "exposure_share": 1.0,
            "claims": float(df["ClaimNb"].sum()), "observed_freq": np.nan,
            "one_way_relativity": np.nan,
            "glm_relativity": float(np.exp(coef[name])),
            "ci_low": float(np.exp(coef[name] - Z95 * se)),
            "ci_high": float(np.exp(coef[name] + Z95 * se)),
        })

    # Base frequency: all factors at their base level, numeric factors at the exposure-weighted mean
    reference = {name: float(np.average(features[name], weights=exposure)) for name in spec["numeric"]}
    for name, value in reference.items():
        log_base_rate += coef[name] * value
    base = {
        "frequency": float(np.exp(log_base_rate)),
        "base_levels": base_levels,
        "numeric_reference": reference,
    }
    return pd.DataFrame(rows), base


def format_table(table: pd.DataFrame, base: dict) -> str:
    lines = [f"Base frequency: {base['frequency']:.4f} claims per year",
             "  at base levels " + ", ".join(f"{f}={lvl}" for f, lvl in base["base_levels"].items())
             + "".join(f", {k}={v:.1f}" for k, v in base["numeric_reference"].items()), ""]
    for factor, group in table.groupby("factor", sort=False):
        lines.append(f"{factor}")
        lines.append(f"  {'level':<12}{'expo %':>8}{'one-way':>9}{'GLM':>8}{'95% CI':>16}")
        for row in group.itertuples():
            one_way = "" if np.isnan(row.one_way_relativity) else f"{row.one_way_relativity:.3f}"
            mark = " (base)" if row.is_base else ""
            lines.append(
                f"  {row.level:<12}{row.exposure_share * 100:>7.1f}%{one_way:>9}"
                f"{row.glm_relativity:>8.3f}{f'{row.ci_low:.3f}-{row.ci_high:.3f}':>16}{mark}")
        lines.append("")
    return "\n".join(lines)


def run(model_dir: str, data_csv: str, output_dir: str, plot: bool = True) -> pd.DataFrame:
    model_path = Path(model_dir)
    extract_if_needed(model_path)
    pipeline = joblib.load(model_path / "glm.joblib")
    table, base = glm_relativities(pipeline, pd.read_csv(data_csv))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "relativities.csv", index=False)
    (out / "relativities_base.json").write_text(json.dumps(base, indent=2))
    print(format_table(table, base))
    print(f"Saved to {out / 'relativities.csv'}")
    if plot:
        try:
            from insurance_pricing.plots import plot_relativities

            print(f"Chart saved to {plot_relativities(table, base, out / 'relativities.png')}")
        except ImportError:
            print("No chart drawn: install matplotlib with  pip install -e \".[analysis]\"")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models", help="folder with glm.joblib")
    parser.add_argument("--data", required=True, help="CSV the GLM was fitted on (e.g. train.csv)")
    parser.add_argument("--output-dir", default="analysis")
    parser.add_argument("--no-plot", action="store_true", help="skip the chart")
    args = parser.parse_args()
    run(args.model_dir, args.data, args.output_dir, plot=not args.no_plot)
