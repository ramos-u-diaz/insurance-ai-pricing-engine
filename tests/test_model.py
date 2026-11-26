import json

import joblib
import pandas as pd
import pytest

from insurance_pricing import train
from insurance_pricing.data import TARGET, add_target, split
from insurance_pricing.features import RAW_COLUMNS
from insurance_pricing.model import build_pipeline


@pytest.fixture(scope="module")
def fitted(raw_df):
    df = add_target(raw_df)
    pipe = build_pipeline(n_estimators=50, max_depth=4)
    pipe.fit(df[RAW_COLUMNS], df[TARGET])
    return pipe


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
    freq = add_target(raw_df)[TARGET]
    assert freq.max() <= (raw_df["ClaimNb"] / raw_df["Exposure"]).quantile(0.99)


# ── The fix, end to end ──────────────────────────────────────────────────────
def test_single_row_prediction_responds_to_area(fitted):
    """The legacy serving path scored every Area the same. This must not."""
    low = fitted.predict(one_policy(Area="A"))[0]
    high = fitted.predict(one_policy(Area="F"))[0]
    assert high > low


def test_single_row_matches_batch_prediction(fitted):
    """Scoring a policy alone must equal scoring it inside a batch."""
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
def test_train_main_writes_model_and_metrics(raw_csv, tmp_path):
    results = train.main(raw_csv, str(tmp_path))
    assert (tmp_path / "model.joblib").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["test"]["mae"] == results["test"]["mae"]
    assert saved["test"]["rows"] > 0
