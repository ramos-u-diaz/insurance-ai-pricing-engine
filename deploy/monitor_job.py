"""Run the drift check as a SageMaker Processing job.

    python -m deploy.monitor_job --current s3://<bucket>/monitoring/incoming/recent.csv

The reference data is the training data behind the model that is currently live
(the newest Approved registry version), so the check always answers: "does what
the model is seeing now still look like what it was trained on?"

The job runs the same `insurance_pricing.monitor` command you can run locally.
It writes drift_report.json to s3://<bucket>/monitoring/<job name>/ and this
script prints the result.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

from botocore.exceptions import WaiterError

from deploy.config import DeployConfig, load_config
from deploy.endpoint import latest_approved, model_data_url
from deploy.pipeline import read_image_uri

PROC = "/opt/ml/processing"
# SageMaker names the training output folder like pipelines-<run id>-Train-<suffix>
TRAINING_RUN = re.compile(r"pipelines-([a-z0-9]+)-Train-")


def training_run_id(model_url: str) -> str:
    """Pipeline run that produced a model archive, read from its S3 path."""
    match = TRAINING_RUN.search(model_url)
    if not match:
        raise ValueError(f"Cannot tell which pipeline run made this model: {model_url}")
    return match.group(1)


def reference_uri(cfg: DeployConfig, run_id: str) -> str:
    """The training split that run produced."""
    return f"s3://{cfg.bucket}/pipeline/runs/{run_id}/splits/train/train.csv"


def job_request(cfg: DeployConfig, image_uri: str, job_name: str, *, reference: str,
                current: str, model: str) -> dict:
    """Arguments for create_processing_job. Pure function: easy to test, touches nothing."""
    current_file = current.rsplit("/", 1)[-1]
    output = f"s3://{cfg.bucket}/monitoring/{job_name}"

    def source(name: str, uri: str) -> dict:
        return {
            "InputName": name,
            "S3Input": {
                "S3Uri": uri, "LocalPath": f"{PROC}/{name}", "S3DataType": "S3Prefix",
                "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated",
            },
        }

    return {
        "ProcessingJobName": job_name,
        "RoleArn": cfg.role_arn,
        "AppSpecification": {
            "ImageUri": image_uri,
            "ContainerEntrypoint": ["python", "-m", "insurance_pricing.monitor"],
            "ContainerArguments": [
                "--reference", f"{PROC}/reference/train.csv",
                "--current", f"{PROC}/current/{current_file}",
                "--model-dir", f"{PROC}/model",
                "--output-dir", f"{PROC}/output",
                # ALERT makes the job exit with an error, so SageMaker marks it Failed and the
                # "failed drift job" alert fires. The table is also printed to the job's logs.
                "--fail-on-alert",
            ],
        },
        "ProcessingResources": {"ClusterConfig": {
            "InstanceCount": 1, "InstanceType": cfg.instance_type, "VolumeSizeInGB": 10}},
        "ProcessingInputs": [
            source("reference", reference), source("current", current), source("model", model)],
        "ProcessingOutputConfig": {"Outputs": [{
            "OutputName": "report",
            "S3Output": {"S3Uri": output, "LocalPath": f"{PROC}/output",
                         "S3UploadMode": "EndOfJob"},
        }]},
        "StoppingCondition": {"MaxRuntimeInSeconds": 1800},
    }


def main() -> None:
    import boto3

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", required=True, help="S3 URI of a CSV of recent policies")
    parser.add_argument("--version", type=int, help="registry version (default: newest Approved)")
    parser.add_argument("--image-uri", help="default: the one build_image saved")
    args = parser.parse_args()
    if not args.current.startswith("s3://"):
        sys.exit("--current must be an S3 URI, e.g. s3://bucket/monitoring/incoming/recent.csv")

    cfg = load_config()
    sm = boto3.client("sagemaker", region_name=cfg.region)
    package = latest_approved(sm, cfg.model_package_group, args.version)
    model = model_data_url(package)
    reference = reference_uri(cfg, training_run_id(model))
    job_name = f"drift-check-{time.strftime('%Y%m%d-%H%M%S')}"
    request = job_request(cfg, read_image_uri(args.image_uri), job_name,
                          reference=reference, current=args.current, model=model)

    print(f"Registry version : {package['ModelPackageVersion']}")
    print(f"Reference (train): {reference}")
    print(f"Current          : {args.current}")
    sm.create_processing_job(**request)
    print(f"Started {job_name}; waiting (a few minutes)...")
    try:
        sm.get_waiter("processing_job_completed_or_stopped").wait(
            ProcessingJobName=job_name, WaiterConfig={"Delay": 15, "MaxAttempts": 80})
    except WaiterError as exc:
        # The waiter also raises when the job ends Failed. That is expected when the
        # drift status is ALERT, so carry on and look at the job and its report.
        if "Max attempts exceeded" in str(exc):
            raise

    job = sm.describe_processing_job(ProcessingJobName=job_name)
    status = job["ProcessingJobStatus"]

    report_uri = f"s3://{cfg.bucket}/monitoring/{job_name}/drift_report.json"
    bucket, key = report_uri[len("s3://"):].split("/", 1)
    s3 = boto3.client("s3", region_name=cfg.region)
    try:  # a job that ends in ALERT is marked Failed, so look for the report either way
        body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    except s3.exceptions.NoSuchKey:
        body = None

    if body is not None:
        from insurance_pricing.monitor import print_summary

        print()
        print_summary(json.loads(body.read()))
        print(f"\nFull report: {report_uri}")
        if status == "Failed":
            print("(SageMaker shows this job as Failed on purpose: ALERT status fails the job.)")
    elif status != "Completed":
        sys.exit(f"Job {status}: {job.get('FailureReason', 'no reason given')}\n"
                 "No report was uploaded. The job's logs in CloudWatch have the details.")
    else:
        sys.exit(f"Job completed but no report found at {report_uri}")


if __name__ == "__main__":
    main()
