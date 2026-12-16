import numpy as np
import pytest

from insurance_pricing.data import add_target
from insurance_pricing.model import build_pipeline, fit
from insurance_pricing.partial_dependence import xgb_relativities
from insurance_pricing.relativities import glm_relativities


@pytest.fixture
def fitted(raw_df):
    data = add_target(raw_df)
    xgb = fit(build_pipeline("poisson", n_estimators=30, max_depth=3), data, kind="poisson")
    glm = fit(build_pipeline("glm"), data, kind="glm")
    return data, xgb, glm


def test_base_level_is_one_and_levels_match_glm(fitted):
    data, xgb, glm = fitted
    _, base = glm_relativities(glm, data)
    table = xgb_relativities(xgb, data, base["base_levels"], n_background=200)
    for factor, level in base["base_levels"].items():
        row = table[(table["factor"] == factor) & (table["level"] == level)]
        assert row["xgb_relativity"].iloc[0] == pytest.approx(1.0)
    assert set(table["factor"]) == set(base["base_levels"])


def test_relativities_are_positive_and_finite_where_data_exists(fitted):
    data, xgb, glm = fitted
    _, base = glm_relativities(glm, data)
    table = xgb_relativities(xgb, data, base["base_levels"], n_background=200)
    present = table.dropna(subset=["xgb_relativity"])
    assert len(present) > 0
    assert np.isfinite(present["xgb_relativity"]).all()
    assert (present["xgb_relativity"] > 0).all()
