import numpy as np
import pytest

from insurance_pricing import metrics
from insurance_pricing.data import add_target
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.model import build_pipeline, fit
from insurance_pricing.segments import segment_table, unit_deviance


@pytest.fixture
def models(raw_df):
    data = add_target(raw_df)
    glm = fit(build_pipeline("glm"), data, kind="glm")
    xgb = fit(build_pipeline("poisson", n_estimators=40, max_depth=3), data, kind="poisson")
    return data, glm, xgb


def test_unit_deviance_matches_sklearn_total(models):
    data, glm, _ = models
    pred = glm.predict(data[RAW_COLUMNS])
    rate = data["ClaimNb"] / data["Exposure"]
    mine = np.average(unit_deviance(rate, pred), weights=data["Exposure"])
    assert mine == pytest.approx(metrics.poisson_deviance(data["ClaimNb"], pred, data["Exposure"]))


def test_total_gain_equals_the_difference_in_model_deviance(models):
    data, glm, xgb = models
    _, per_year = segment_table(data, glm, xgb)
    expected = (metrics.poisson_deviance(data["ClaimNb"], glm.predict(data[RAW_COLUMNS]), data["Exposure"])
                - metrics.poisson_deviance(data["ClaimNb"], xgb.predict(data[RAW_COLUMNS]), data["Exposure"]))
    assert per_year == pytest.approx(expected)


def test_gain_shares_add_up_within_each_factor(models):
    data, glm, xgb = models
    table, _ = segment_table(data, glm, xgb)
    for factor, part in table.groupby("factor"):
        assert part["gain_share"].sum() == pytest.approx(1.0), factor
        assert part["exposure_share"].sum() == pytest.approx(1.0), factor


def test_same_model_twice_has_no_gain(models):
    data, glm, _ = models
    table, per_year = segment_table(data, glm, glm)
    assert per_year == pytest.approx(0.0, abs=1e-12)
    assert table["gain_index"].abs().max() == pytest.approx(0.0, abs=1e-6) or table["gain_index"].isna().all()
