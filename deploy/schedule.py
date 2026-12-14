"""Run the drift check automatically, on a schedule.

    python -m deploy.schedule create              # weekly, Monday 09:00 Central (default)
    python -m deploy.schedule create --cron "cron(0 9 1 * ? *)"   # e.g. first of each month
    python -m deploy.schedule status              # show the schedule
    python -m deploy.schedule delete              # remove it

Uses Amazon EventBridge Scheduler: a timer that, on each tick, asks SageMaker to start
the same drift-check job `deploy.monitor_job` runs by hand. Nothing keeps running
between ticks, so it costs essentially nothing.

The job compares the file at s3://<bucket>/monitoring/incoming/latest.csv (whatever
process delivers your recent policies should overwrite it) against the training data
behind the model that is Approved WHEN YOU RUN `create`. After approving a new model,
run `create` again to point the schedule at it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from deploy.config import DeployConfig, load_config
from deploy.endpoint import latest_approved, model_data_url
from deploy.monitor_job import job_request, reference_uri, training_run_id
from deploy.pipeline import read_image_uri

SCHEDULE_NAME = "insurance-drift-check-weekly"
ROLE_NAME = "insurance-drift-scheduler-role"
DEFAULT_CRON = "cron(0 9 ? * MON *)"
TIMEZONE = "America/Chicago"
SCHEDULER_TARGET = "arn:aws:scheduler:::aws-sdk:sagemaker:createProcessingJob"
# EventBridge Scheduler fills this in with a unique id on every run, so job names never collide.
RUN_ID = "<aws.scheduler.execution-id>"


def incoming_uri(cfg: DeployConfig) -> str:
    return f"s3://{cfg.bucket}/monitoring/incoming/latest.csv"


def target_input(cfg: DeployConfig, image_uri: str, reference: str, current: str, model: str) -> dict:
    """The SageMaker request the scheduler sends on each tick."""
    return job_request(cfg, image_uri, f"drift-{RUN_ID}", reference=reference,
                       current=current, model=model)


def trust_policy() -> dict:
    return {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "scheduler.amazonaws.com"},
        "Action": "sts:AssumeRole"}]}


def permissions_policy(cfg: DeployConfig) -> dict:
    """The scheduler may start processing jobs and hand SageMaker our execution role. Nothing else."""
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": "sagemaker:CreateProcessingJob",
         "Resource": f"arn:aws:sagemaker:{cfg.region}:{cfg.account_id}:processing-job/*"},
        {"Effect": "Allow", "Action": "iam:PassRole", "Resource": cfg.role_arn,
         "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}},
    ]}


def ensure_role(iam, cfg: DeployConfig) -> str:
    """Use the scheduler role if an admin already created it; otherwise try to create it."""
    try:
        arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
        print(f"Using existing role {ROLE_NAME}")
        return arn
    except iam.exceptions.NoSuchEntityException:
        pass
    arn = iam.create_role(
        RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(trust_policy()),
        Description="Lets EventBridge Scheduler start the drift-check job",
    )["Role"]["Arn"]
    iam.put_role_policy(RoleName=ROLE_NAME, PolicyName="start-drift-check",
                        PolicyDocument=json.dumps(permissions_policy(cfg)))
    print(f"Created role {ROLE_NAME}")
    return arn


def create(cfg: DeployConfig, image_uri: str, cron: str) -> None:
    import boto3

    sm = boto3.client("sagemaker", region_name=cfg.region)
    package = latest_approved(sm, cfg.model_package_group)
    model = model_data_url(package)
    reference = reference_uri(cfg, training_run_id(model))
    current = incoming_uri(cfg)
    role_arn = ensure_role(boto3.client("iam"), cfg)

    scheduler = boto3.client("scheduler", region_name=cfg.region)
    request = {
        "Name": SCHEDULE_NAME,
        "ScheduleExpression": cron,
        "ScheduleExpressionTimezone": TIMEZONE,
        "FlexibleTimeWindow": {"Mode": "OFF"},
        "State": "ENABLED",
        "Description": f"Drift check against registry version {package['ModelPackageVersion']}",
        "Target": {
            "Arn": SCHEDULER_TARGET, "RoleArn": role_arn,
            "Input": json.dumps(target_input(cfg, image_uri, reference, current, model)),
        },
    }
    for attempt in range(8):  # a brand-new role takes a few seconds to become usable
        try:
            try:
                scheduler.create_schedule(**request)
                verb = "Created"
            except scheduler.exceptions.ConflictException:
                scheduler.update_schedule(**request)
                verb = "Updated"
            break
        except scheduler.exceptions.ValidationException as exc:
            if attempt == 7 or "assume" not in str(exc).lower():
                raise
            time.sleep(10)
    print(f"{verb} schedule {SCHEDULE_NAME}: {cron} ({TIMEZONE})")
    print(f"Compares  : {current}")
    print(f"Against   : training data of registry version {package['ModelPackageVersion']}")


def status(cfg: DeployConfig) -> None:
    import boto3

    scheduler = boto3.client("scheduler", region_name=cfg.region)
    try:
        info = scheduler.get_schedule(Name=SCHEDULE_NAME)
    except scheduler.exceptions.ResourceNotFoundException:
        print(f"{SCHEDULE_NAME}: no schedule")
        return
    print(f"{SCHEDULE_NAME}: {info['State']}  {info['ScheduleExpression']} ({info.get('ScheduleExpressionTimezone')})")
    print(info.get("Description", ""))


def delete(cfg: DeployConfig) -> None:
    import boto3

    scheduler = boto3.client("scheduler", region_name=cfg.region)
    try:
        scheduler.delete_schedule(Name=SCHEDULE_NAME)
        print(f"Deleted schedule {SCHEDULE_NAME}")
    except scheduler.exceptions.ResourceNotFoundException:
        print("No schedule to delete.")
    print(f"(The IAM role {ROLE_NAME} is left in place; it only lets the scheduler start the job.)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p_create = sub.add_parser("create", help="create or update the schedule")
    p_create.add_argument("--cron", default=DEFAULT_CRON)
    p_create.add_argument("--image-uri", help="default: the one build_image saved")
    sub.add_parser("status", help="show the schedule")
    sub.add_parser("delete", help="remove the schedule")
    args = parser.parse_args()

    cfg = load_config()
    if args.action == "create":
        create(cfg, read_image_uri(args.image_uri), args.cron)
    elif args.action == "status":
        status(cfg)
    else:
        delete(cfg)


if __name__ == "__main__":
    sys.exit(main())
