import numpy as np
import pandas as pd
import pytest

from insurance_pricing.data import add_target
from insurance_pricing.features import CATEGORIES, FEATURE_SETS
from insurance_pricing.model import build_pipeline, fit
from insurance_pricing.relativities import glm_relativities

POLICY = {"DrivAge": 40, "VehAge": 5, "VehPower": 6, "BonusMalus": 60,
          "Area": "C", "VehGas": "Regular", "Density": 1500}


@pytest.fixture(scope="module")
def fitted(raw_df):
    data = add_target(raw_df)
    pipeline = fit(build_pipeline("glm"), data, kind="glm")
    table, base = glm_relativities(pipeline, data)
    return pipeline, table, base


def test_one_row_per_level_plus_numeric_factors(fitted):
    _, table, _ = fitted
    expected = sum(len(CATEGORIES[f]) for f in FEATURE_SETS["glm"]["categorical"])
    expected += len(FEATURE_SETS["glm"]["numeric"])
    assert len(table) == expected


def test_base_level_is_the_largest_exposure_level_with_relativity_one(fitted):
    _, table, _ = fitted
    for factor, group in table[table["factor"].isin(FEATURE_SETS["glm"]["categorical"])].groupby("factor"):
        base = group[group["is_base"]]
        assert len(base) == 1
        assert base["exposure"].iloc[0] == group["exposure"].max()
        assert base["glm_relativity"].iloc[0] == pytest.approx(1.0)
        assert base["ci_low"].iloc[0] == pytest.approx(1.0)
        assert base["ci_high"].iloc[0] == pytest.approx(1.0)


def test_exposure_shares_sum_to_one_within_each_factor(fitted):
    _, table, _ = fitted
    for factor in FEATURE_SETS["glm"]["categorical"]:
        assert table.loc[table["factor"] == factor, "exposure_share"].sum() == pytest.approx(1.0)


def test_confidence_interval_brackets_the_estimate(fitted):
    _, table, _ = fitted
    assert (table["ci_low"] <= table["glm_relativity"] + 1e-9).all()
    assert (table["glm_relativity"] <= table["ci_high"] + 1e-9).all()


def test_relativity_matches_what_the_model_actually_predicts(fitted):
    """Changing only Area must change the prediction by exactly the relativity ratio."""
    pipeline, table, _ = fitted
    area = table[table["factor"] == "Area"].set_index("level")["glm_relativity"]
    low = pipeline.predict(pd.DataFrame([{**POLICY, "Area": "A"}]))[0]
    high = pipeline.predict(pd.DataFrame([{**POLICY, "Area": "F"}]))[0]
    assert high / low == pytest.approx(area["F"] / area["A"], rel=1e-6)
    assert area["F"] > area["A"]  # the synthetic data has a strong area effect


def test_base_frequency_reproduces_a_base_level_prediction(fitted):
    """A policy at every base level (and mean VehPower) should be priced at the base frequency."""
    pipeline, table, base = fitted
    base_rows = table[table["is_base"]].set_index("factor")["level"]
    # pick raw values that land in each base band
    pick = {
        "DrivAge_Group": {"18-25": 22, "26-35": 30, "36-50": 42, "51-65": 58, "65+": 70},
        "VehAge_Group": {"New": 0, "1-5": 3, "6-10": 8, "11-20": 15, "Old": 30},
        "BonusMalus_Group": {"50-59": 55, "60-69": 65, "70-79": 75, "80-89": 85,
                             "90-99": 95, "100-119": 110, "120-149": 130, "150+": 170},
    }
    policy = {
        "Area": base_rows["Area"], "VehGas": base_rows["VehGas"],
        "DrivAge": pick["DrivAge_Group"][base_rows["DrivAge_Group"]],
        "VehAge": pick["VehAge_Group"][base_rows["VehAge_Group"]],
        "BonusMalus": pick["BonusMalus_Group"][base_rows["BonusMalus_Group"]],
        "VehPower": base["numeric_reference"]["VehPower"], "Density": 1500,
    }
    predicted = pipeline.predict(pd.DataFrame([policy]))[0]
    assert predicted == pytest.approx(base["frequency"], rel=1e-6)


def test_one_way_and_glm_relativities_differ_when_factors_overlap(raw_df):
    """Fuel type has no effect of its own, but travels with the risky areas (partial overlap)."""
    rng = np.random.default_rng(7)
    df = raw_df.copy()
    risky_area = df["Area"].isin(["E", "F"]).to_numpy()
    diesel = rng.random(len(df)) < np.where(risky_area, 0.85, 0.15)
    df["VehGas"] = np.where(diesel, "Diesel", "Regular")
    data = add_target(df)
    table, _ = glm_relativities(fit(build_pipeline("glm"), data, kind="glm"), data)
    gas = table[table["factor"] == "VehGas"].set_index("level").loc["Diesel"]
    # the one-way view credits diesel with the area effect; the GLM sees it has no effect of its own
    assert gas["one_way_relativity"] > 1.5
    assert gas["glm_relativity"] == pytest.approx(1.0, abs=0.15)
    assert gas["ci_low"] <= 1.0 <= gas["ci_high"]
