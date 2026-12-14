import json

import pytest

from deploy.config import load_config
from deploy.schedule import RUN_ID, permissions_policy, target_input, trust_policy

MODEL = "s3://b/pipeline/models/pipelines-rejfg7kcl87e-Train-CNwT7pPPm8/output/model.tar.gz"


@pytest.fixture
def cfg():
    return load_config(account_id="123456789012")


def test_each_scheduled_run_gets_a_unique_job_name(cfg):
    request = target_input(cfg, "img:1", "s3://b/ref.csv", "s3://b/latest.csv", MODEL)
    assert RUN_ID in request["ProcessingJobName"]  # EventBridge swaps this for a new id each run
    assert "ProcessingJobName" in json.dumps(request)  # still valid JSON the scheduler can send


def test_scheduler_policy_is_narrow(cfg):
    policy = permissions_policy(cfg)
    actions = [s["Action"] for s in policy["Statement"]]
    assert actions == ["sagemaker:CreateProcessingJob", "iam:PassRole"]
    pass_role = policy["Statement"][1]
    assert pass_role["Resource"] == cfg.role_arn  # only our execution role, not any role
    assert "*" not in pass_role["Resource"]


def test_only_the_scheduler_can_assume_its_role():
    principal = trust_policy()["Statement"][0]["Principal"]["Service"]
    assert principal == "scheduler.amazonaws.com"
