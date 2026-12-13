import json
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError

from deploy.build_image import build_command, lifecycle_policy, push_command
from deploy.config import load_config
from deploy.preflight import (
    check_bucket_and_data,
    check_running_costs,
    trusts_service,
)


@pytest.fixture
def cfg():
    return load_config(account_id="123456789012")


# ── Config ───────────────────────────────────────────────────────────────────
def test_config_derives_names_from_account_and_region(cfg):
    assert cfg.bucket == "insurance-pricing-engine-123456789012-us-east-2"
    assert cfg.role_arn == (
        f"arn:aws:iam::123456789012:role/service-role/{cfg.role_name}"
    )  # SageMaker-created roles live under /service-role/
    assert cfg.raw_s3_uri.startswith("s3://insurance-pricing-engine-123456789012-us-east-2/data/raw/")
    assert cfg.image_uri("abc123") == (
        "123456789012.dkr.ecr.us-east-2.amazonaws.com/insurance-pricing:abc123"
    )


def test_config_role_can_be_overridden():
    cfg = load_config(account_id="123456789012", role_name="OtherRole")
    assert cfg.role_arn.endswith("/OtherRole")


def test_config_file_contains_no_account_id():
    from deploy.config import DEFAULT_PATH

    text = DEFAULT_PATH.read_text()
    assert "225635015471" not in text


# ── Trust policy parsing ─────────────────────────────────────────────────────
def policy(effect="Allow", service="sagemaker.amazonaws.com"):
    return {"Statement": [{"Effect": effect, "Principal": {"Service": service},
                           "Action": "sts:AssumeRole"}]}


def test_trusts_service_true_for_sagemaker():
    assert trusts_service(policy(), "sagemaker.amazonaws.com")


def test_trusts_service_handles_lists_and_single_statement_dict():
    doc = {"Statement": {"Effect": "Allow",
                         "Principal": {"Service": ["ec2.amazonaws.com", "sagemaker.amazonaws.com"]}}}
    assert trusts_service(doc, "sagemaker.amazonaws.com")


def test_trusts_service_false_for_other_service_or_deny():
    assert not trusts_service(policy(service="lambda.amazonaws.com"), "sagemaker.amazonaws.com")
    assert not trusts_service(policy(effect="Deny"), "sagemaker.amazonaws.com")
    assert not trusts_service({"Statement": [{"Effect": "Allow", "Principal": {"AWS": "arn:x"}}]},
                              "sagemaker.amazonaws.com")


# ── Preflight checks with fake AWS clients ───────────────────────────────────
def not_found(operation: str) -> ClientError:
    return ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, operation)


class FakeS3:
    def __init__(self, bucket_ok=True, object_ok=True):
        self.bucket_ok, self.object_ok = bucket_ok, object_ok

    def head_bucket(self, Bucket):
        if not self.bucket_ok:
            raise not_found("HeadBucket")

    def head_object(self, Bucket, Key):
        if not self.object_ok:
            raise not_found("HeadObject")
        return {"ContentLength": 30_000_000}


def test_preflight_bucket_and_data_ok(cfg):
    results = check_bucket_and_data(FakeS3(), cfg)
    assert [r.status for r in results] == ["OK", "OK"]


def test_preflight_reports_missing_data_and_stops_on_missing_bucket(cfg):
    assert [r.status for r in check_bucket_and_data(FakeS3(object_ok=False), cfg)] == ["OK", "FAIL"]
    assert [r.status for r in check_bucket_and_data(FakeS3(bucket_ok=False), cfg)] == ["FAIL"]


def test_preflight_warns_about_running_endpoints():
    sm = SimpleNamespace(list_endpoints=lambda: {"Endpoints": [
        {"EndpointName": "insurance-frequency-endpoint", "EndpointStatus": "InService"}]})
    (result,) = check_running_costs(sm)
    assert result.status == "WARN" and "insurance-frequency-endpoint" in result.detail

    clean = SimpleNamespace(list_endpoints=lambda: {"Endpoints": []})
    assert check_running_costs(clean)[0].status == "OK"


# ── Image build helpers ──────────────────────────────────────────────────────
def test_lifecycle_policy_keeps_newest_images():
    rule = lifecycle_policy(5)["rules"][0]
    assert rule["selection"]["countNumber"] == 5
    assert rule["action"] == {"type": "expire"}
    json.dumps(lifecycle_policy(5))  # must be serializable for the AWS API


def test_build_command_targets_linux_amd64_and_the_requested_stage():
    cmd = build_command("repo:tag", "pipeline")
    assert cmd[:2] == ["docker", "build"]
    assert "linux/amd64" in cmd
    assert "--provenance=false" in cmd
    assert cmd[cmd.index("--target") + 1] == "pipeline"
    assert cmd[cmd.index("-t") + 1] == "repo:tag"


def test_push_command_uses_docker_manifest_format_that_endpoints_accept():
    cmd = push_command("repo/img:tag", "sagemaker")
    assert "oci-mediatypes=false" in " ".join(cmd)
    assert "linux/amd64" in cmd
    assert cmd[cmd.index("--target") + 1] == "sagemaker"
