"""Offline tests: build the pipeline definition (no AWS calls, nothing runs)."""
import json

import pytest

pytest.importorskip("sagemaker")

from deploy.config import load_config
from deploy.pipeline import build_pipeline

ACCOUNT = "123456789012"


@pytest.fixture(scope="module")
def definition(monkeypatch_module=None):
    cfg = load_config(account_id=ACCOUNT)
    pipeline = build_pipeline(cfg, cfg.image_uri("abc1234"))
    return cfg, json.loads(pipeline.definition())


def test_steps_in_order(definition):
    _, d = definition
    assert [s["Name"] for s in d["Steps"]] == ["Prepare", "Train", "Evaluate", "QualityGate"]


def test_register_only_behind_the_gate(definition):
    _, d = definition
    gate = d["Steps"][3]
    assert gate["Type"] == "Condition"
    assert len(gate["Arguments"]["Conditions"]) == 3
    assert [s["Name"] for s in gate["Arguments"]["IfSteps"]] == ["RegisterModel-RegisterModel"]
    assert gate["Arguments"]["ElseSteps"] == []


def test_registered_as_pending_manual_approval(definition):
    _, d = definition
    register = d["Steps"][3]["Arguments"]["IfSteps"][0]
    assert register["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"
    assert register["Arguments"]["ModelPackageGroupName"] == "InsuranceFrequencyModels"


def test_commands_and_folders_wired(definition):
    _, d = definition
    prepare, train, evaluate = d["Steps"][:3]
    assert prepare["Arguments"]["AppSpecification"]["ContainerEntrypoint"] == [
        "python", "-m", "insurance_pricing.prepare"]
    assert train["Arguments"]["AlgorithmSpecification"]["ContainerEntrypoint"] == [
        "python", "-m", "insurance_pricing.train"]
    assert evaluate["Arguments"]["AppSpecification"]["ContainerEntrypoint"] == [
        "python", "-m", "insurance_pricing.evaluate"]


def test_pipeline_parameters_have_defaults(definition):
    _, d = definition
    params = {p["Name"]: p["DefaultValue"] for p in d["Parameters"]}
    assert params == {"MinGini": 0.30, "MaxAbsCalibrationError": 0.05}


def test_image_comes_from_argument_not_hardcoded(definition):
    cfg, d = definition
    assert cfg.image_uri("abc1234") in json.dumps(d)


def test_start_requires_upsert(monkeypatch):
    import sys

    from deploy import pipeline

    monkeypatch.setattr(sys, "argv", ["pipeline", "--start"])
    with pytest.raises(SystemExit):
        pipeline.main()
