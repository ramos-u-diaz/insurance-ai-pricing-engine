import json

import joblib
import pandas as pd
import pytest

from insurance_pricing import train
from insurance_pricing.data import add_target, split
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.model import KINDS, build_pipeline, fit


@pytest.fixture(scope="module")
def fitted(raw_df):
    df = add_target(raw_df)
    return fit(build_pipeline("poisson", n_estimators=50, max_depth=4), df)


def one_policy(**overrides) -> pd.DataFrame:
    base = {
        "DrivAge": 40, "VehAge": 5, "VehPower": 6, "BonusMalus": 60,
        "Area": "C", "VehGas": "Regular", "Density": 1500,
    }
    base.update(overrides)
    return pd.DataFrame([base])


# ── Data ─────────────────────────────────────────────────────────────────────
def test_split_sizes_and_no_overlap(raw_df):
    train_df, val_df, test_df = split(add_target(raw_df))
    assert len(train_df) + len(val_df) + len(test_df) == len(raw_df)
    assert not set(train_df.index) & set(test_df.index)
    assert not set(train_df.index) & set(val_df.index)
    assert not set(val_df.index) & set(test_df.index)


def test_target_is_clipped(raw_df):
    freq = add_target(raw_df)["Frequency"]
    assert freq.max() <= (raw_df["ClaimNb"] / raw_df["Exposure"]).quantile(0.99)


# ── Poisson model ────────────────────────────────────────────────────────────
def test_poisson_predictions_are_positive(fitted, raw_df):
    assert (fitted.predict(raw_df[RAW_COLUMNS]) > 0).all()


def test_unknown_kind_raises():
    with pytest.raises(ValueError, match="kind must be"):
        build_pipeline("nonsense")


def test_single_row_prediction_responds_to_area(fitted):
    """The legacy serving path scored every Area the same. This must not."""
    low = fitted.predict(one_policy(Area="A"))[0]
    high = fitted.predict(one_policy(Area="F"))[0]
    assert high > low


def test_single_row_matches_batch_prediction(fitted):
    batch = pd.concat([one_policy(Area=a) for a in "ABCDEF"], ignore_index=True)
    batch_pred = fitted.predict(batch)
    for i, area in enumerate("ABCDEF"):
        single = fitted.predict(one_policy(Area=area))[0]
        assert single == pytest.approx(batch_pred[i], rel=1e-5)


def test_pipeline_survives_save_and_load(fitted, tmp_path):
    joblib.dump(fitted, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    p = one_policy(Area="E")
    assert loaded.predict(p)[0] == pytest.approx(fitted.predict(p)[0])


# ── Training script ──────────────────────────────────────────────────────────
def test_train_main_writes_outputs(raw_csv, tmp_path):
    results = train.main(raw_csv, str(tmp_path))
    for name in ("model.joblib", "metrics.json", "calibration_area.csv",
                 "calibration_bonusmalus.csv", "calibration_drivage.csv"):
        assert (tmp_path / name).exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["poisson"]["test"]["gini"] == results["poisson"]["test"]["gini"]
    assert saved["poisson"]["test"]["min_prediction"] > 0
    assert {"glm", "baseline", "poisson"} <= set(saved)


# ── GLM and portfolio calibration ────────────────────────────────────────────
@pytest.mark.parametrize("kind", ["poisson", "glm"])
def test_portfolio_calibration(raw_df, kind):
    """Regression test for the notebook bug (exposure applied twice made the
    GLM predict ~2x too high). Total predicted claims must match actual."""
    df = add_target(raw_df)
    model = fit(build_pipeline(kind), df, kind)
    pred = model.predict(df[RAW_COLUMNS])
    actual = df["ClaimNb"].sum() / df["Exposure"].sum()
    predicted = (pred * df["Exposure"]).sum() / df["Exposure"].sum()
    assert predicted == pytest.approx(actual, rel=0.05)


def test_glm_predictions_positive_and_respond_to_area(raw_df):
    df = add_target(raw_df)
    glm = fit(build_pipeline("glm"), df, "glm")
    assert (glm.predict(df[RAW_COLUMNS]) > 0).all()
    assert glm.predict(one_policy(Area="F"))[0] > glm.predict(one_policy(Area="A"))[0]


def test_all_kinds_build():
    for kind in KINDS:
        build_pipeline(kind)
