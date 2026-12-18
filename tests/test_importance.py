import numpy as np
import pytest

from insurance_pricing import metrics
from insurance_pricing.data import add_target
from insurance_pricing.features import FEATURE_SETS, RAW_COLUMNS
from insurance_pricing.importance import (
    CONCEPT_FEATURES,
    compare,
    feature_of,
    permutation_importance,
    shap_contributions,
    shap_importance,
)
from insurance_pricing.model import build_pipeline, fit


@pytest.fixture
def driven_by_bonus_malus(raw_df):
    """Claims depend on bonus-malus only, so that variable must dominate any importance measure."""
    data = add_target(raw_df)
    rate = 0.03 * np.where(data["BonusMalus"] >= 100, 5.0, 1.0)
    data["ClaimNb"] = np.random.default_rng(0).poisson(rate * data["Exposure"])
    xgb = fit(build_pipeline("poisson", n_estimators=60, max_depth=3), data, kind="poisson")
    glm = fit(build_pipeline("glm"), data, kind="glm")
    return data, glm, xgb


def test_shap_contributions_rebuild_the_prediction(driven_by_bonus_malus):
    data, _, xgb = driven_by_bonus_malus
    contributions, bias = shap_contributions(xgb, data)
    rebuilt = np.exp(contributions.sum(axis=1).to_numpy() + bias)
    np.testing.assert_allclose(rebuilt, xgb.predict(data[RAW_COLUMNS]), rtol=1e-4)


def test_every_encoded_column_maps_to_a_known_feature(driven_by_bonus_malus):
    data, _, xgb = driven_by_bonus_malus
    columns = xgb[:-1].transform(data[RAW_COLUMNS]).columns
    known = {f for features in CONCEPT_FEATURES.values() for f in features}
    assert {feature_of(c) for c in columns} <= known
    spec = FEATURE_SETS["tree"]
    assert known == set(spec["numeric"]) | set(spec["categorical"])


def test_shap_ranks_the_driving_variable_first(driven_by_bonus_malus):
    data, _, xgb = driven_by_bonus_malus
    _, concepts = shap_importance(xgb, data)
    assert concepts.index[0] == "Bonus-malus"


def test_permutation_ranks_the_driving_variable_first(driven_by_bonus_malus):
    data, glm, xgb = driven_by_bonus_malus
    for model in (glm, xgb):
        assert permutation_importance(model, data).idxmax() == "Bonus-malus"


def test_a_variable_the_glm_never_sees_has_zero_permutation_importance(driven_by_bonus_malus):
    data, glm, _ = driven_by_bonus_malus
    # the GLM has no Density column, only Area, so scrambling Density alone changes nothing
    shuffled = data[RAW_COLUMNS].copy()
    shuffled["Density"] = data["Density"].to_numpy()[::-1]
    np.testing.assert_allclose(glm.predict(shuffled), glm.predict(data[RAW_COLUMNS]))
    assert metrics.poisson_deviance(data["ClaimNb"], glm.predict(shuffled), data["Exposure"]) >= 0


def test_compare_shares_add_up(driven_by_bonus_malus):
    data, glm, xgb = driven_by_bonus_malus
    table, features = compare(data, glm, xgb)
    assert table["shap_share_%"].sum() == pytest.approx(100.0)
    assert set(table.index) == set(CONCEPT_FEATURES)
    assert (features >= 0).all()


def test_importance_chart_is_written(driven_by_bonus_malus, tmp_path):
    pytest.importorskip("matplotlib")
    from insurance_pricing.plots import plot_importance

    data, glm, xgb = driven_by_bonus_malus
    table, _ = compare(data, glm, xgb)
    path = plot_importance(table, tmp_path / "importance.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
