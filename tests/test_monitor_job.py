import pytest

from deploy.config import load_config
from deploy.monitor_job import job_request, reference_uri, training_run_id

MODEL = ("s3://b/pipeline/models/pipelines-rejfg7kcl87e-Train-CNwT7pPPm8/output/model.tar.gz")


@pytest.fixture
def cfg():
    return load_config(account_id="123456789012")


def test_training_run_is_read_from_the_model_path():
    assert training_run_id(MODEL) == "rejfg7kcl87e"


def test_unrecognised_model_path_is_refused():
    with pytest.raises(ValueError):
        training_run_id("s3://b/some/other/model.tar.gz")


def test_reference_is_the_train_split_of_that_run(cfg):
    assert reference_uri(cfg, "rejfg7kcl87e").endswith("/pipeline/runs/rejfg7kcl87e/splits/train/train.csv")


def test_job_runs_the_monitor_command_on_the_right_inputs(cfg):
    req = job_request(cfg, "img:1", "drift-check-1", reference="s3://b/ref/train.csv",
                      current="s3://b/in/recent.csv", model=MODEL)
    assert req["AppSpecification"]["ContainerEntrypoint"] == ["python", "-m", "insurance_pricing.monitor"]
    args = req["AppSpecification"]["ContainerArguments"]
    assert args[args.index("--current") + 1] == "/opt/ml/processing/current/recent.csv"
    assert {i["InputName"] for i in req["ProcessingInputs"]} == {"reference", "current", "model"}
    assert req["RoleArn"] == cfg.role_arn
    assert req["ProcessingOutputConfig"]["Outputs"][0]["S3Output"]["S3Uri"].endswith(
        "/monitoring/drift-check-1")


def test_job_has_a_runtime_cap(cfg):
    req = job_request(cfg, "img:1", "j", reference="s3://b/r.csv", current="s3://b/c.csv", model=MODEL)
    assert req["StoppingCondition"]["MaxRuntimeInSeconds"] <= 3600


def test_alert_status_fails_the_job_so_the_failure_alert_fires(cfg):
    req = job_request(cfg, "img:1", "j", reference="s3://b/r.csv", current="s3://b/c.csv", model=MODEL)
    assert "--fail-on-alert" in req["AppSpecification"]["ContainerArguments"]
