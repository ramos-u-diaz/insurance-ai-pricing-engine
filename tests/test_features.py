import pandas as pd
import pytest

from insurance_pricing.features import (
    CATEGORIES,
    MODEL_FEATURES,
    add_features,
    build_preprocessor,
)


def policy(**overrides) -> pd.DataFrame:
    base = {
        "DrivAge": 35, "VehAge": 5, "VehPower": 6, "BonusMalus": 60,
        "Area": "C", "VehGas": "Regular", "Density": 1500,
    }
    base.update(overrides)
    return pd.DataFrame([base])


# ── Feature engineering ──────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "age, expected",
    [(18, "18-25"), (25, "18-25"), (26, "26-35"), (35, "26-35"),
     (36, "36-50"), (50, "36-50"), (51, "51-65"), (65, "51-65"), (66, "65+")],
)
def test_driver_age_group_boundaries(age, expected):
    assert add_features(policy(DrivAge=age))["DrivAge_Group"].iloc[0] == expected


@pytest.mark.parametrize(
    "age, expected",
    [(0, "New"), (1, "New"), (2, "1-5"), (5, "1-5"), (6, "6-10"),
     (10, "6-10"), (11, "11-20"), (20, "11-20"), (21, "Old")],
)
def test_vehicle_age_group_boundaries(age, expected):
    assert add_features(policy(VehAge=age))["VehAge_Group"].iloc[0] == expected


def test_high_power_threshold():
    assert add_features(policy(VehPower=8))["High_Power"].iloc[0] == 0
    assert add_features(policy(VehPower=9))["High_Power"].iloc[0] == 1


def test_missing_raw_column_raises():
    with pytest.raises(ValueError, match="Missing required columns"):
        add_features(policy().drop(columns=["BonusMalus"]))


# ── The single-row encoding bug in the legacy code ───────────────────────────
def legacy_encode(df: pd.DataFrame) -> pd.DataFrame:
    """What scripts/inference.py does today."""
    return pd.get_dummies(df[MODEL_FEATURES], drop_first=True)


def test_legacy_get_dummies_collapses_categoricals_for_one_row():
    """Documents the bug: Area A and Area F encode identically."""
    row_a = legacy_encode(add_features(policy(Area="A")))
    row_f = legacy_encode(add_features(policy(Area="F")))
    # No dummy columns survive for a single-row frame, so the model can
    # never see the difference between Area A and Area F.
    assert list(row_a.columns) == list(row_f.columns)
    assert not any(c.startswith("Area_") for c in row_f.columns)


# ── The fix ──────────────────────────────────────────────────────────────────
def encode(df: pd.DataFrame) -> pd.DataFrame:
    return build_preprocessor().fit(add_features(df)).transform(add_features(df))


def test_encoder_single_row_distinguishes_categories():
    enc_a = encode(policy(Area="A"))
    enc_f = encode(policy(Area="F"))
    assert enc_a["Area_A"].iloc[0] == 1 and enc_a["Area_F"].iloc[0] == 0
    assert enc_f["Area_F"].iloc[0] == 1 and enc_f["Area_A"].iloc[0] == 0


def test_encoder_output_columns_are_stable_across_batch_sizes():
    one = encode(policy())
    many = encode(pd.concat([policy(Area=a) for a in CATEGORIES["Area"]]))
    assert list(one.columns) == list(many.columns)


def test_encoder_unknown_category_does_not_crash():
    enc = encode(policy(Area="Z"))
    assert enc[[f"Area_{a}" for a in CATEGORIES["Area"]]].iloc[0].sum() == 0


@pytest.mark.parametrize(
    "bm, expected",
    [(50, "50-59"), (60, "50-59"), (61, "60-69"), (100, "90-99"),
     (101, "100-119"), (150, "120-149"), (151, "150+"), (230, "150+")],
)
def test_bonus_malus_group_boundaries(bm, expected):
    assert add_features(policy(BonusMalus=bm))["BonusMalus_Group"].iloc[0] == expected


def test_glm_encoder_drops_base_level():
    enc = build_preprocessor("glm").fit(add_features(policy())).transform(add_features(policy()))
    assert "Area_A" not in enc.columns and "Area_B" in enc.columns


def test_out_of_range_age_does_not_crash():
    enc = encode(policy(DrivAge=150))
    assert len(enc) == 1
