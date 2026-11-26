"""Actuarial evaluation metrics for a frequency model.

All metrics are exposure-aware: a policy that was insured for 0.1 years
counts for less than one insured for a full year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

EPS = 1e-6  # floor so a non-positive prediction cannot break the deviance


def poisson_deviance(claims, pred_rate, exposure) -> float:
    """Exposure-weighted mean Poisson deviance (lower is better).

    Predictions are floored at EPS, so the old squared-error model (which can
    predict negatives) can still be scored on the same scale.
    """
    rate = np.asarray(claims) / np.asarray(exposure)
    pred = np.clip(np.asarray(pred_rate, dtype=float), EPS, None)
    return float(mean_poisson_deviance(rate, pred, sample_weight=np.asarray(exposure)))


def _lorenz_area(claims, pred_rate, exposure) -> float:
    """Area under the Lorenz curve when policies are ranked by predicted risk."""
    claims, pred, expo = map(np.asarray, (claims, pred_rate, exposure))
    order = np.argsort(pred, kind="stable")
    cum_expo = np.cumsum(expo[order]) / expo.sum()
    cum_claims = np.cumsum(claims[order]) / claims.sum()
    x = np.concatenate([[0.0], cum_expo])
    y = np.concatenate([[0.0], cum_claims])
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))  # trapezoid rule


def gini(claims, pred_rate, exposure) -> float:
    """Normalized Gini: how well the model *ranks* risk (0 = random, 1 = perfect).

    Ranks by predicted frequency, then compares the share of claims captured
    to the share of exposure. Divided by the best possible Gini (ranking by the
    true claim rate), so values are comparable across datasets.
    """
    claims, pred, expo = map(np.asarray, (claims, pred_rate, exposure))
    model = 1 - 2 * _lorenz_area(claims, pred, expo)
    perfect = 1 - 2 * _lorenz_area(claims, claims / expo, expo)
    return float(model / perfect)


def calibration_table(df: pd.DataFrame, pred_rate, by: str, bins=None) -> pd.DataFrame:
    """Actual vs predicted frequency per segment (the 'A vs E' table).

    `by` is a column name; pass `bins` to cut a numeric column first.
    A calibrated model has actual ~= predicted in every row.
    """
    work = pd.DataFrame({
        "segment": pd.cut(df[by], bins=bins) if bins is not None else df[by],
        "claims": df["ClaimNb"].to_numpy(),
        "exposure": df["Exposure"].to_numpy(),
    })
    work["pred_claims"] = np.asarray(pred_rate) * work["exposure"]

    g = work.groupby("segment", observed=True).agg(
        exposure=("exposure", "sum"),
        claims=("claims", "sum"),
        pred_claims=("pred_claims", "sum"),
    )
    g["actual_freq"] = g["claims"] / g["exposure"]
    g["pred_freq"] = g["pred_claims"] / g["exposure"]
    g["ratio"] = g["pred_freq"] / g["actual_freq"]
    return g.drop(columns="pred_claims").round(4)
