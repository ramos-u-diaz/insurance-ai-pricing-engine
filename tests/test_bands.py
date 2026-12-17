import numpy as np
import pandas as pd
import pytest

from insurance_pricing import metrics
from insurance_pricing.bands import (
    BM_SPLIT,
    VEHAGE_SPLIT,
    add_band_features,
    build_banded_glm,
    compare,
)
from insurance_pricing.data import add_target
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.model import build_pipeline, fit


def test_split_bands_put_exact_values_where_expected(raw_df):
    df = raw_df.iloc[:6].copy()
    df["BonusMalus"] = [50, 55, 59, 60, 61, 230]
    df["VehAge"] = [0, 1, 2, 5, 20, 21]
    out = add_band_features(df, vehage=VEHAGE_SPLIT, bm=BM_SPLIT)
    assert out["BonusMalus_Group"].tolist() == ["50", "51-59", "51-59", "60", "61-70", "151+"]
    assert out["VehAge_Group"].tolist() == ["0", "1", "2-5", "2-5", "11-20", "21+"]
    assert not out[["BonusMalus_Group", "VehAge_Group"]].isna().any().any()


def test_without_replacement_matches_the_plain_glm(raw_df):
    data = add_target(raw_df)
    mine = fit(build_banded_glm(), data, kind="glm")
    plain = fit(build_pipeline("glm", alpha=1e-6, tol=1e-10, max_iter=5000), data, kind="glm")
    np.testing.assert_allclose(mine.predict(data[RAW_COLUMNS]), plain.predict(data[RAW_COLUMNS]), rtol=1e-4)


def test_split_bands_fit_a_real_vehicle_age_zero_effect_better(raw_df):
    data = add_target(raw_df)
    rate = 0.05 * np.where(data["VehAge"] == 0, 3.0, 1.0)
    data["ClaimNb"] = np.random.default_rng(0).poisson(rate * data["Exposure"])
    deviance = {}
    for name, kwargs in {"coarse": {}, "split": {"vehage": VEHAGE_SPLIT}}.items():
        model = fit(build_banded_glm(**kwargs), data, kind="glm")
        deviance[name] = metrics.poisson_deviance(
            data["ClaimNb"], model.predict(data[RAW_COLUMNS]), data["Exposure"])
    assert deviance["split"] < deviance["coarse"]


def test_compare_reports_each_variant_and_the_gap_closed(raw_df):
    data = add_target(raw_df)
    xgb = fit(build_pipeline("poisson", n_estimators=20, max_depth=3), data, kind="poisson")
    scores, checks = compare(data, data, xgb)
    assert list(scores.index) == ["GLM", "+ vehicle age split", "+ bonus-malus split", "XGBoost"]
    assert scores.loc["GLM", "gini_gap_closed"] == pytest.approx(0.0)
    assert scores.loc["XGBoost", "gini_gap_closed"] == pytest.approx(1.0)
    assert isinstance(checks, pd.DataFrame) and "XGBoost" in checks.columns
