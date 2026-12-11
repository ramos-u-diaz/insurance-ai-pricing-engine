"""The three pipeline stages run as plain folder-in / folder-out commands."""
import json
import shutil
import tarfile

import pandas as pd
import pytest

from insurance_pricing import evaluate, prepare, train
from insurance_pricing.data import load_raw, read_splits, validate_raw


# ── Data validation ──────────────────────────────────────────────────────────
def test_clean_data_has_no_errors(raw_df):
    assert validate_raw(raw_df) == ([], [])


def test_missing_columns_are_reported(raw_df):
    errors, _ = validate_raw(raw_df.drop(columns=["BonusMalus"]))
    assert errors == ["missing columns: ['BonusMalus']"]


@pytest.mark.parametrize(
    "column, value, expected",
    [
        ("Area", "'A'", "Area has unexpected values"),       # stray quotes from a bad export
        ("VehGas", "Electric", "VehGas has unexpected values"),
        ("Exposure", 0.0, "Exposure <= 0"),
        ("ClaimNb", -1, "negative ClaimNb"),
    ],
)
def test_bad_values_are_errors(raw_df, column, value, expected):
    bad = raw_df.copy()
    if column in ("Area", "VehGas"):  # text columns only; keep numeric columns numeric
        bad[column] = bad[column].astype(object)
    bad.loc[bad.index[0], column] = value
    errors, _ = validate_raw(bad)
    assert any(expected in e for e in errors)


def test_nulls_and_non_numeric_are_errors(raw_df):
    nulls = raw_df.copy()
    nulls.loc[0, "DrivAge"] = None
    assert any("null values" in e for e in validate_raw(nulls)[0])
    text = raw_df.copy()
    text["Density"] = "lots"
    assert any("should be numeric" in e for e in validate_raw(text)[0])


def test_out_of_range_values_only_warn(raw_df):
    odd = raw_df.copy()
    odd.loc[0, "DrivAge"] = 150
    errors, warnings = validate_raw(odd)
    assert errors == []
    assert any("DrivAge" in w for w in warnings)


def test_load_raw_refuses_invalid_data(raw_df, tmp_path):
    bad = raw_df.copy()
    bad["Area"] = "Z"
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="failed validation"):
        load_raw(path)


# ── Stage 1: prepare ─────────────────────────────────────────────────────────
def test_prepare_writes_split_folders_and_summary(raw_csv, raw_df, tmp_path):
    summary = prepare.run(raw_csv, str(tmp_path))
    for name in ("train", "val", "test"):
        assert (tmp_path / name / f"{name}.csv").exists()
    assert sum(s["rows"] for s in summary.values()) == len(raw_df)
    assert json.loads((tmp_path / "prepare_summary.json").read_text()) == summary


def test_prepare_accepts_a_folder_like_sagemaker_provides(raw_csv, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    shutil.copy(raw_csv, input_dir / "freMTPL2freq.csv")
    summary = prepare.run(str(input_dir), str(tmp_path / "out"))
    assert summary["train"]["rows"] > 0


# ── Stages chained, the way the pipeline will run them ───────────────────────
@pytest.fixture(scope="module")
def stage_outputs(raw_csv, tmp_path_factory):
    root = tmp_path_factory.mktemp("stages")
    prepare.run(raw_csv, str(root / "splits"))
    direct = train.main(raw_csv, str(root / "direct"))
    from_splits = train.main_from_splits(str(root / "splits"), str(root / "model"))
    return root, direct, from_splits


def test_training_from_splits_matches_training_from_raw(stage_outputs):
    _, direct, from_splits = stage_outputs
    assert from_splits["poisson"]["test"] == direct["poisson"]["test"]
    assert from_splits["glm"]["test"]["gini"] == direct["glm"]["test"]["gini"]


def test_evaluate_reads_a_sagemaker_style_model_archive(stage_outputs, tmp_path):
    root, _, from_splits = stage_outputs
    model_dir = tmp_path / "model_input"
    model_dir.mkdir()
    # SageMaker hands the evaluation step a single model.tar.gz
    with tarfile.open(model_dir / "model.tar.gz", "w:gz") as tar:
        for name in ("model.joblib", "glm.joblib"):
            tar.add(root / "model" / name, arcname=name)

    result = evaluate.run(str(model_dir), str(root / "splits"), str(tmp_path / "evaluation"))

    saved = json.loads((tmp_path / "evaluation" / "evaluation.json").read_text())
    assert saved == result
    assert result["poisson"]["test"]["gini"] == from_splits["poisson"]["test"]["gini"]
    assert {"gini", "poisson_deviance", "calibration_error"} <= set(result["poisson"]["test"])


def test_evaluate_fails_clearly_without_a_model(stage_outputs, tmp_path):
    root, _, _ = stage_outputs
    with pytest.raises(FileNotFoundError, match="model.joblib"):
        evaluate.run(str(tmp_path), str(root / "splits"), str(tmp_path / "out"))


def test_read_splits_round_trip_preserves_rows(stage_outputs, raw_df):
    root, _, _ = stage_outputs
    train_df, val_df, test_df = read_splits(root / "splits")
    assert len(train_df) + len(val_df) + len(test_df) == len(raw_df)
    assert isinstance(train_df, pd.DataFrame) and "Frequency" in train_df
