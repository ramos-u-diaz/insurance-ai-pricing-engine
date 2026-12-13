"""Deploy the approved model from the registry as a live SageMaker endpoint.

    python -m deploy.endpoint up      # create the endpoint from the latest Approved version (~5-10 min)
    python -m deploy.endpoint test    # send one policy to it and print the prediction
    python -m deploy.endpoint status  # is it running?
    python -m deploy.endpoint down    # DELETE everything (endpoints bill every hour they exist)

Only versions marked Approved in the registry can be deployed. The model files
come from the registry; the serving container comes from ECR.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from deploy.build_image import uri_file
from deploy.config import DeployConfig, load_config

SAMPLE_POLICY = {
    "DrivAge": 40, "VehAge": 5, "VehPower": 6, "BonusMalus": 60,
    "Area": "C", "VehGas": "Regular", "Density": 1500,
}


def latest_approved(sm, group: str, version: int | None = None) -> dict:
    """Newest Approved model package in the group (or a specific version, which must be Approved)."""
    summaries = sm.list_model_packages(
        ModelPackageGroupName=group, ModelApprovalStatus="Approved",
        SortBy="CreationTime", SortOrder="Descending",
    )["ModelPackageSummaryList"]
    if version is not None:
        summaries = [s for s in summaries if s["ModelPackageVersion"] == version]
    if not summaries:
        raise SystemExit(
            f"No Approved model in {group}"
            + (f" with version {version}" if version else "")
            + ". Approve a version in the registry first."
        )
    arn = summaries[0]["ModelPackageArn"]
    return sm.describe_model_package(ModelPackageName=arn)


def model_data_url(package: dict) -> str:
    return package["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]


def resource_names(cfg: DeployConfig, version: int, stamp: str) -> tuple[str, str]:
    """(model name, endpoint-config name): unique per deploy, so redeploys never collide."""
    base = f"{cfg.endpoint_name}-v{version}-{stamp}"
    return base, base


def endpoint_exists(sm, name: str) -> bool:
    try:
        sm.describe_endpoint(EndpointName=name)
        return True
    except sm.exceptions.ClientError as exc:
        if "Could not find" in str(exc) or "does not exist" in str(exc):
            return False
        raise


def read_serving_image(explicit: str | None) -> str:
    if explicit:
        return explicit
    path = uri_file("sagemaker")
    if path.exists():
        return path.read_text().strip()
    sys.exit("No serving image. Run `python -m deploy.build_image --target sagemaker` or pass --image-uri.")


def up(cfg: DeployConfig, image_uri: str, version: int | None) -> None:
    import boto3

    sm = boto3.client("sagemaker", region_name=cfg.region)
    if endpoint_exists(sm, cfg.endpoint_name):
        sys.exit(f"{cfg.endpoint_name} already exists. Run `python -m deploy.endpoint down` first.")

    package = latest_approved(sm, cfg.model_package_group, version)
    ver = package["ModelPackageVersion"]
    print(f"Deploying registry version {ver} ({package['ModelApprovalStatus']})")
    print(f"Model files : {model_data_url(package)}")
    print(f"Container   : {image_uri}")

    model_name, config_name = resource_names(cfg, ver, time.strftime("%Y%m%d-%H%M%S"))
    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=cfg.role_arn,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data_url(package),
            "Environment": {"MODEL_VERSION": f"registry-v{ver}"},
        },
    )
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InstanceType": cfg.serving_instance_type,
            "InitialInstanceCount": 1,
        }],
    )
    sm.create_endpoint(EndpointName=cfg.endpoint_name, EndpointConfigName=config_name)
    print(f"\nCreating {cfg.endpoint_name} on {cfg.serving_instance_type} (about 5-10 minutes)...")
    print("REMINDER: it bills while it exists. When done: python -m deploy.endpoint down")
    sm.get_waiter("endpoint_in_service").wait(
        EndpointName=cfg.endpoint_name, WaiterConfig={"Delay": 30, "MaxAttempts": 40}
    )
    print("Endpoint is InService. Try: python -m deploy.endpoint test")


def test(cfg: DeployConfig) -> None:
    import boto3

    runtime = boto3.client("sagemaker-runtime", region_name=cfg.region)
    response = runtime.invoke_endpoint(
        EndpointName=cfg.endpoint_name,
        ContentType="application/json",
        Body=json.dumps({"policies": [SAMPLE_POLICY]}),
    )
    print("Sent :", SAMPLE_POLICY)
    print("Got  :", json.loads(response["Body"].read()))


def status(cfg: DeployConfig) -> None:
    import boto3

    sm = boto3.client("sagemaker", region_name=cfg.region)
    if not endpoint_exists(sm, cfg.endpoint_name):
        print(f"{cfg.endpoint_name}: not running (nothing billing).")
        return
    info = sm.describe_endpoint(EndpointName=cfg.endpoint_name)
    print(f"{cfg.endpoint_name}: {info['EndpointStatus']}  (billing while it exists)")


def down(cfg: DeployConfig) -> None:
    """Delete the endpoint, its config(s) and model(s). Safe to run when nothing exists."""
    import boto3

    sm = boto3.client("sagemaker", region_name=cfg.region)
    config_names, model_names = set(), set()
    if endpoint_exists(sm, cfg.endpoint_name):
        info = sm.describe_endpoint(EndpointName=cfg.endpoint_name)
        config_names.add(info["EndpointConfigName"])
        sm.delete_endpoint(EndpointName=cfg.endpoint_name)
        print(f"Deleted endpoint {cfg.endpoint_name}")
    for name in config_names:
        for variant in sm.describe_endpoint_config(EndpointConfigName=name)["ProductionVariants"]:
            model_names.add(variant["ModelName"])
        sm.delete_endpoint_config(EndpointConfigName=name)
        print(f"Deleted endpoint config {name}")
    for name in model_names:
        sm.delete_model(ModelName=name)
        print(f"Deleted model {name}")
    # Leftovers from a failed or earlier deploy of ours
    prefix = cfg.endpoint_name + "-v"
    for item in sm.list_endpoint_configs(NameContains=prefix)["EndpointConfigs"]:
        sm.delete_endpoint_config(EndpointConfigName=item["EndpointConfigName"])
        print(f"Deleted leftover endpoint config {item['EndpointConfigName']}")
    for item in sm.list_models(NameContains=prefix)["Models"]:
        sm.delete_model(ModelName=item["ModelName"])
        print(f"Deleted leftover model {item['ModelName']}")
    print("Done. Nothing from this project is billing now.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p_up = sub.add_parser("up", help="create the endpoint")
    p_up.add_argument("--version", type=int, help="registry version (default: newest Approved)")
    p_up.add_argument("--image-uri", help="serving image (default: the one build_image saved)")
    sub.add_parser("test", help="send a sample policy")
    sub.add_parser("status", help="show whether it is running")
    sub.add_parser("down", help="delete the endpoint and everything it created")
    args = parser.parse_args()

    cfg = load_config()
    if args.action == "up":
        up(cfg, read_serving_image(args.image_uri), args.version)
    elif args.action == "test":
        test(cfg)
    elif args.action == "status":
        status(cfg)
    else:
        down(cfg)


if __name__ == "__main__":
    main()
