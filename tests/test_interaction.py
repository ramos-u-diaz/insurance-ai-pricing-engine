import numpy as np

from insurance_pricing import metrics
from insurance_pricing.data import add_target
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.interaction import BM_BAND, CELLS, build_glm, compare
from insurance_pricing.model import build_pipeline, fit


def _with_real_interaction(raw_df, seed=0):
    """Claims where being young AND having a bad bonus-malus is much riskier than either alone."""
    data = add_target(raw_df)
    young = data["DrivAge"] <= 25
    bad = data["BonusMalus"] >= 100
    rate = 0.05 * (1 + 3 * (young & bad))
    data["ClaimNb"] = np.random.default_rng(seed).poisson(rate * data["Exposure"])
    return data


def test_every_bonus_malus_band_has_a_group():
    from insurance_pricing.features import BONUS_MALUS_LABELS

    assert set(BM_BAND) == set(BONUS_MALUS_LABELS)
    assert len(CELLS) == 15


def test_both_models_predict_positive_rates(raw_df):
    data = add_target(raw_df)
    for flag in (False, True):
        model = fit(build_glm(interaction=flag), data, kind="glm")
        assert (model.predict(data[RAW_COLUMNS]) > 0).all()


def test_without_interaction_matches_the_plain_glm(raw_df):
    data = add_target(raw_df)
    mine = fit(build_glm(interaction=False), data, kind="glm")
    plain = fit(build_pipeline("glm", alpha=1e-6, tol=1e-10, max_iter=5000), data, kind="glm")
    np.testing.assert_allclose(mine.predict(data[RAW_COLUMNS]), plain.predict(data[RAW_COLUMNS]), rtol=1e-4)


def test_interaction_term_fits_a_real_interaction_better(raw_df):
    data = _with_real_interaction(raw_df)
    scores = {}
    for flag in (False, True):
        model = fit(build_glm(interaction=flag), data, kind="glm")
        scores[flag] = metrics.poisson_deviance(
            data["ClaimNb"], model.predict(data[RAW_COLUMNS]), data["Exposure"])
    assert scores[True] < scores[False]


def test_compare_returns_scores_and_relativities(raw_df):
    data = _with_real_interaction(raw_df)
    xgb = fit(build_pipeline("poisson", n_estimators=20, max_depth=3), data, kind="poisson")
    scores, relativities = compare(data, data, xgb)
    assert list(scores.index) == ["GLM", "GLM + age x bonus-malus", "XGBoost"]
    assert {"GLM", "GLM + age x bonus-malus", "XGBoost"} <= set(relativities.columns)
    assert relativities["GLM"].dropna().gt(0).all()
