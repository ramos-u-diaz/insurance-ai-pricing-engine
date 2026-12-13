"""Load deployment settings from config.toml.

The AWS account ID is never stored: it is read from your credentials (STS),
so the repo contains nothing account-specific.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("config.toml")


@dataclass(frozen=True)
class DeployConfig:
    region: str
    account_id: str
    bucket: str
    role_name: str
    role_path: str  # e.g. "service-role/" (SageMaker-created roles); "" if none
    raw_key: str
    ecr_repository: str
    keep_last_images: int
    pipeline_name: str
    model_package_group: str
    instance_type: str
    endpoint_name: str = "insurance-frequency-endpoint"
    serving_instance_type: str = "ml.m5.large"

    @property
    def role_arn(self) -> str:
        return f"arn:aws:iam::{self.account_id}:role/{self.role_path}{self.role_name}"

    @property
    def raw_s3_uri(self) -> str:
        return f"s3://{self.bucket}/{self.raw_key}"

    @property
    def registry(self) -> str:
        return f"{self.account_id}.dkr.ecr.{self.region}.amazonaws.com"

    @property
    def repository_uri(self) -> str:
        return f"{self.registry}/{self.ecr_repository}"

    def image_uri(self, tag: str) -> str:
        return f"{self.repository_uri}:{tag}"


def current_account_id(region: str) -> str:
    import boto3  # imported lazily so config can be used without AWS installed

    return boto3.client("sts", region_name=region).get_caller_identity()["Account"]


def load_config(
    path: Path | str = DEFAULT_PATH,
    account_id: str | None = None,
    role_name: str | None = None,
) -> DeployConfig:
    raw = tomllib.loads(Path(path).read_text())
    region = raw["aws"]["region"]
    account = account_id or current_account_id(region)
    return DeployConfig(
        region=region,
        account_id=account,
        bucket=raw["aws"]["bucket_template"].format(account_id=account, region=region),
        role_name=role_name or raw["aws"]["role_name"],
        role_path=raw["aws"].get("role_path", ""),
        raw_key=raw["data"]["raw_key"],
        ecr_repository=raw["ecr"]["repository"],
        keep_last_images=raw["ecr"]["keep_last_images"],
        pipeline_name=raw["pipeline"]["name"],
        model_package_group=raw["pipeline"]["model_package_group"],
        instance_type=raw["pipeline"]["instance_type"],
        endpoint_name=raw.get("endpoint", {}).get("name", "insurance-frequency-endpoint"),
        serving_instance_type=raw.get("endpoint", {}).get("instance_type", "ml.m5.large"),
    )
