import json

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import make_raw

from insurance_pricing.data import add_target
from insurance_pricing.model import build_pipeline, fit
from insurance_pricing.monitor import (
    compare,
    psi_categorical,
    psi_numeric,
    run,
    status_for,
)


@pytest.fixture(scope="module")
def reference():
    return make_raw(4000, seed=1)


def test_identical_data_has_no_drift(reference):
    report = compare(reference, reference.copy())
    assert report["status"] == "OK"
    assert all(f["psi"] == 0 for f in report["features"].values())


def test_fresh_sample_from_same_population_is_ok(reference):
    report = compare(reference, make_raw(4000, seed=2))
    assert report["status"] == "OK"


def test_shifted_driver_age_raises_an_alert_on_that_feature_only(reference):
    shifted = make_raw(4000, seed=2)
    shifted["DrivAge"] = (shifted["DrivAge"] * 0.5).clip(18).astype(int)  # a much younger book
    report = compare(reference, shifted)
    assert report["status"] == "ALERT"
    assert report["features"]["DrivAge"]["status"] == "ALERT"
    assert report["features"]["VehGas"]["status"] == "OK"


def test_category_mix_shift_is_detected(reference):
    shifted = make_raw(4000, seed=2)
    shifted["Area"] = np.where(np.arange(len(shifted)) % 2 == 0, "F", shifted["Area"])
    assert compare(reference, shifted)["features"]["Area"]["status"] != "OK"


def test_new_category_level_does_not_crash():
    a = pd.Series(["A", "B", "A", "B"])
    b = pd.Series(["A", "B", "Z", "Z"])
    assert psi_categorical(a, b) > 0.25


def test_psi_is_never_negative_and_grows_with_the_shift():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 5000))
    small = psi_numeric(base, pd.Series(rng.normal(0.2, 1, 5000)))
    large = psi_numeric(base, pd.Series(rng.normal(1.5, 1, 5000)))
    assert 0 <= small < large


def test_status_thresholds():
    assert [status_for(x) for x in (0.0, 0.1, 0.24, 0.25, 1.0)] == [
        "OK", "WARN", "WARN", "ALERT", "ALERT"]


def test_missing_columns_are_reported(reference):
    with pytest.raises(ValueError, match="columns"):
        compare(reference, reference.drop(columns=["Area"]))


def test_prediction_drift_is_checked_when_a_model_is_given(reference):
    model = fit(build_pipeline("poisson", n_estimators=100, max_depth=3, learning_rate=0.3), add_target(reference))
    shifted = make_raw(4000, seed=2)
    shifted["Area"] = "F"  # the book moves entirely into the highest-risk area
    report = compare(reference, shifted, model)
    assert report["predictions"]["status"] == "ALERT"
    assert report["predictions"]["mean_current"] > report["predictions"]["mean_reference"]


def test_run_writes_report_file(tmp_path, reference):
    ref_csv, cur_csv = tmp_path / "ref.csv", tmp_path / "cur.csv"
    reference.to_csv(ref_csv, index=False)
    make_raw(2000, seed=3).to_csv(cur_csv, index=False)
    model = fit(build_pipeline("poisson", n_estimators=10, max_depth=3), add_target(reference))
    joblib.dump(model, tmp_path / "model.joblib")

    report = run(str(ref_csv), str(cur_csv), str(tmp_path / "out"), model_dir=str(tmp_path))

    saved = json.loads((tmp_path / "out" / "drift_report.json").read_text())
    assert saved["status"] == report["status"]
    assert "predictions" in saved
