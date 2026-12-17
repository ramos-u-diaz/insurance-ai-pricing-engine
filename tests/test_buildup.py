import pytest

from insurance_pricing.buildup import buildup
from insurance_pricing.data import add_target
from insurance_pricing.features import add_features
from insurance_pricing.model import build_pipeline, fit
from insurance_pricing.relativities import glm_relativities


def test_first_step_is_the_one_way(raw_df):
    data = add_target(raw_df)
    table = buildup(data, "Area").set_index("level")
    grouped = add_features(data).groupby("Area")[["ClaimNb", "Exposure"]].sum()
    observed = grouped["ClaimNb"] / grouped["Exposure"]
    base = grouped["Exposure"].idxmax()
    for level in table.index:
        assert table.loc[level, "alone"] == pytest.approx(observed[level] / observed[base], rel=1e-3)


def test_last_step_matches_the_full_glm(raw_df):
    data = add_target(raw_df)
    table = buildup(data, "VehAge_Group").set_index("level")
    glm_table, _ = glm_relativities(fit(build_pipeline("glm", tol=1e-10, max_iter=5000), data, kind="glm"), data)
    full = glm_table[glm_table["factor"] == "VehAge_Group"].set_index("level")["glm_relativity"]
    for level in table.index:
        assert table.loc[level, table.columns[-1]] == pytest.approx(full[level], rel=2e-3)


def test_base_level_is_always_one(raw_df):
    table = buildup(add_target(raw_df), "Area")
    assert (table.drop(columns="level").min() <= 1.0 + 1e-9).all()
    assert (table.drop(columns="level") == 1.0).any(axis=0).all()
