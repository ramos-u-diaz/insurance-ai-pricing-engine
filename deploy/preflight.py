"""Read-only check of everything the SageMaker layer depends on.

    python -m deploy.preflight
    python -m deploy.preflight --role AmazonSageMaker-ExecutionRole-20260404T103631

Creates and changes nothing. Prints OK / WARN / FAIL / INFO for each check and
exits non-zero if anything failed.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass

from botocore.exceptions import BotoCoreError, ClientError

from deploy.config import DeployConfig, load_config

SAGEMAKER_SERVICE = "sagemaker.amazonaws.com"
AWS_ERRORS = (ClientError, BotoCoreError)


@dataclass
class Result:
    status: str  # OK | WARN | FAIL | INFO
    name: str
    detail: str = ""


def trusts_service(trust_policy: dict, service: str) -> bool:
    """True if the role's trust policy lets `service` assume it."""
    statements = trust_policy.get("Statement", [])
    if isinstance(statements, dict):
        statements = [statements]
    for statement in statements:
        if statement.get("Effect") != "Allow":
            continue
        principal = statement.get("Principal", {})
        services = principal.get("Service", []) if isinstance(principal, dict) else []
        if isinstance(services, str):
            services = [services]
        if service in services:
            return True
    return False


def _error_code(exc: Exception) -> str:
    if isinstance(exc, ClientError):
        return exc.response.get("Error", {}).get("Code", "ClientError")
    return type(exc).__name__


def check_identity(sts) -> Result:
    identity = sts.get_caller_identity()
    return Result("OK", "AWS credentials", identity["Arn"])


def check_bucket_and_data(s3, cfg: DeployConfig) -> list[Result]:
    results = []
    try:
        s3.head_bucket(Bucket=cfg.bucket)
        results.append(Result("OK", "S3 bucket", cfg.bucket))
    except AWS_ERRORS as exc:
        return [Result("FAIL", "S3 bucket", f"{cfg.bucket}: {_error_code(exc)}")]
    try:
        head = s3.head_object(Bucket=cfg.bucket, Key=cfg.raw_key)
        results.append(Result("OK", "Raw data", f"{cfg.raw_key} ({head['ContentLength']:,} bytes)"))
    except AWS_ERRORS as exc:
        results.append(Result("FAIL", "Raw data", f"{cfg.raw_key}: {_error_code(exc)}"))
    return results


def check_role(iam, cfg: DeployConfig) -> list[Result]:
    try:
        role = iam.get_role(RoleName=cfg.role_name)["Role"]
    except AWS_ERRORS as exc:
        return [Result("FAIL", "Execution role", f"{cfg.role_name}: {_error_code(exc)}")]

    results = [Result("OK", "Execution role", cfg.role_arn)]
    if trusts_service(role["AssumeRolePolicyDocument"], SAGEMAKER_SERVICE):
        results.append(Result("OK", "Role trusts SageMaker", SAGEMAKER_SERVICE))
    else:
        results.append(Result(
            "FAIL", "Role trusts SageMaker",
            f"{SAGEMAKER_SERVICE} cannot assume this role; pipeline jobs would fail",
        ))
    try:
        attached = iam.list_attached_role_policies(RoleName=cfg.role_name)["AttachedPolicies"]
        names = ", ".join(p["PolicyName"] for p in attached) or "none"
        results.append(Result("INFO", "Role policies", names))
    except AWS_ERRORS as exc:
        results.append(Result("WARN", "Role policies", f"could not list: {_error_code(exc)}"))
    return results


def check_role_permissions(iam, cfg: DeployConfig) -> list[Result]:
    """Ask IAM whether the role could read/write the bucket and pull images."""
    checks = [
        ("S3 read/write", ["s3:GetObject", "s3:PutObject"], f"arn:aws:s3:::{cfg.bucket}/*"),
        (
            "ECR pull",
            ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"],
            f"arn:aws:ecr:{cfg.region}:{cfg.account_id}:repository/{cfg.ecr_repository}",
        ),
    ]
    results = []
    for label, actions, resource in checks:
        try:
            response = iam.simulate_principal_policy(
                PolicySourceArn=cfg.role_arn, ActionNames=actions, ResourceArns=[resource]
            )
        except AWS_ERRORS as exc:
            results.append(Result("WARN", f"Role can {label}", f"could not simulate: {_error_code(exc)}"))
            continue
        denied = [r["EvalActionName"] for r in response["EvaluationResults"]
                  if r["EvalDecision"] != "allowed"]
        if denied:
            results.append(Result("FAIL", f"Role can {label}", "not allowed: " + ", ".join(denied)))
        else:
            results.append(Result("OK", f"Role can {label}"))
    return results


def check_ecr(ecr, cfg: DeployConfig) -> Result:
    try:
        ecr.describe_repositories(repositoryNames=[cfg.ecr_repository])
        return Result("OK", "ECR repository", cfg.repository_uri)
    except AWS_ERRORS as exc:
        if _error_code(exc) == "RepositoryNotFoundException":
            return Result("INFO", "ECR repository", "does not exist yet; build_image will create it")
        return Result("WARN", "ECR repository", f"could not check: {_error_code(exc)}")


def check_registry(sagemaker, cfg: DeployConfig) -> Result:
    try:
        groups = sagemaker.list_model_package_groups(NameContains=cfg.model_package_group)
        found = [g["ModelPackageGroupName"] for g in groups["ModelPackageGroupSummaryList"]]
    except AWS_ERRORS as exc:
        return Result("WARN", "Model package group", f"could not check: {_error_code(exc)}")
    if cfg.model_package_group in found:
        return Result("OK", "Model package group", cfg.model_package_group)
    return Result("INFO", "Model package group", "does not exist yet; the pipeline will create it")


def check_running_costs(sagemaker) -> list[Result]:
    """Anything here bills by the hour."""
    try:
        endpoints = sagemaker.list_endpoints()["Endpoints"]
    except AWS_ERRORS as exc:
        return [Result("WARN", "Running endpoints", f"could not check: {_error_code(exc)}")]
    if not endpoints:
        return [Result("OK", "Running endpoints", "none (nothing billing hourly)")]
    return [Result("WARN", "Running endpoints", f"{e['EndpointName']} ({e['EndpointStatus']})")
            for e in endpoints]


def check_docker() -> Result:
    if not shutil.which("docker"):
        return Result("WARN", "Docker", "docker CLI not found; needed for build_image")
    done = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    if done.returncode == 0:
        return Result("OK", "Docker", "daemon is running")
    return Result("WARN", "Docker", "installed but the daemon is not running (start Docker Desktop)")


def run_checks(cfg: DeployConfig, session) -> list[Result]:
    results = [check_identity(session.client("sts"))]
    results += check_bucket_and_data(session.client("s3"), cfg)
    iam = session.client("iam")
    role_results = check_role(iam, cfg)
    results += role_results
    if role_results[0].status == "OK":
        results += check_role_permissions(iam, cfg)
    results.append(check_ecr(session.client("ecr"), cfg))
    sagemaker = session.client("sagemaker")
    results.append(check_registry(sagemaker, cfg))
    results += check_running_costs(sagemaker)
    results.append(check_docker())
    return results


def main() -> int:
    import boto3

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", help="override role_name from config.toml")
    args = parser.parse_args()

    cfg = load_config(role_name=args.role)
    print(f"Region {cfg.region} | account {cfg.account_id} | role {cfg.role_name}\n")
    results = run_checks(cfg, boto3.Session(region_name=cfg.region))

    for r in results:
        print(f"[{r.status:<4}] {r.name:<24} {r.detail}")
    failures = [r for r in results if r.status == "FAIL"]
    print(f"\n{len(failures)} failure(s), {sum(r.status == 'WARN' for r in results)} warning(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
