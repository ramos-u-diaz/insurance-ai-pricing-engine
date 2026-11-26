import numpy as np
import pandas as pd
import pytest

from insurance_pricing.metrics import calibration_table, gini, poisson_deviance


@pytest.fixture
def portfolio():
    rng = np.random.default_rng(1)
    n = 20000
    expo = rng.uniform(0.2, 1.0, n)
    true_rate = rng.choice([0.03, 0.08, 0.20], n)
    claims = rng.poisson(true_rate * expo)
    return claims, true_rate, expo


def test_gini_perfect_ranking_beats_random(portfolio):
    claims, true_rate, expo = portfolio
    random_pred = np.random.default_rng(2).uniform(0.01, 0.3, len(claims))
    assert gini(claims, true_rate, expo) > 0.3
    assert abs(gini(claims, random_pred, expo)) < 0.05


def test_gini_is_one_for_ranking_by_actual_rate(portfolio):
    claims, _, expo = portfolio
    assert gini(claims, claims / expo, expo) == pytest.approx(1.0)


def test_deviance_lower_for_better_model(portfolio):
    claims, true_rate, expo = portfolio
    flat = np.full(len(claims), (claims.sum() / expo.sum()))
    assert poisson_deviance(claims, true_rate, expo) < poisson_deviance(claims, flat, expo)


def test_deviance_handles_negative_predictions(portfolio):
    claims, _, expo = portfolio
    pred = np.full(len(claims), -0.1)
    assert np.isfinite(poisson_deviance(claims, pred, expo))


def test_calibration_table_ratio_is_one_when_calibrated():
    df = pd.DataFrame({
        "Area": ["A", "A", "B", "B"],
        "ClaimNb": [1, 0, 2, 0],
        "Exposure": [1.0, 1.0, 1.0, 1.0],
    })
    pred = np.array([0.5, 0.5, 1.0, 1.0])  # equals actual freq per area
    table = calibration_table(df, pred, "Area")
    assert table["ratio"].tolist() == [1.0, 1.0]
    assert table.loc["B", "actual_freq"] == 1.0


def test_calibration_table_bins_numeric_column():
    df = pd.DataFrame({
        "DrivAge": [20, 30, 40, 70],
        "ClaimNb": [1, 0, 0, 1],
        "Exposure": [1.0] * 4,
    })
    table = calibration_table(df, np.full(4, 0.5), "DrivAge", bins=[0, 25, 50, 100])
    assert len(table) == 3
