"""The SageMaker pipeline: prepare -> train -> evaluate -> quality gate -> register.

    python -m deploy.pipeline                    # build the definition, print a summary (changes nothing)
    python -m deploy.pipeline --upsert           # create/update the pipeline in SageMaker (no compute cost)
    python -m deploy.pipeline --upsert --start   # also start a run (costs a little compute)
    python -m deploy.pipeline --status           # show the latest run and its steps

Nothing runs on import. Each step just runs one of our package commands inside
our container image; SageMaker's only job is to copy S3 data into the folders
the commands read, and copy their output folders back to S3.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from deploy.config import DeployConfig, load_config

IMAGE_URI_FILE = Path(__file__).with_name(".image_uri")

# Folders inside the containers (the "in tray" and "out tray" of each command)
PROC = "/opt/ml/processing"
PREPARE_ARGS = ["--input", f"{PROC}/input", "--output-dir", f"{PROC}/output"]
TRAIN_ARGS = ["--splits-dir", "/opt/ml/input/data/splits", "--model-dir", "/opt/ml/model"]
EVALUATE_ARGS = [
    "--model-dir", f"{PROC}/model",
    "--splits-dir", f"{PROC}/splits",
    "--output-dir", f"{PROC}/evaluation",
]

# Quality gate defaults (overridable per run). Current production model: Gini ~0.34.
DEFAULT_MIN_GINI = 0.30
DEFAULT_MAX_ABS_CALIBRATION_ERROR = 0.05


def build_pipeline(cfg: DeployConfig, image_uri: str):
    """Build (but do not run) the pipeline. Imports the SageMaker SDK lazily."""
    import boto3
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import TrainingInput
    from sagemaker.model import Model
    from sagemaker.model_metrics import MetricsSource, ModelMetrics
    from sagemaker.processing import ProcessingInput, ProcessingOutput, Processor
    from sagemaker.workflow.condition_step import ConditionStep
    from sagemaker.workflow.conditions import (
        ConditionGreaterThanOrEqualTo,
        ConditionLessThanOrEqualTo,
    )
    from sagemaker.workflow.execution_variables import ExecutionVariables
    from sagemaker.workflow.functions import Join, JsonGet
    from sagemaker.workflow.model_step import ModelStep
    from sagemaker.workflow.parameters import ParameterFloat
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.pipeline_context import PipelineSession
    from sagemaker.workflow.properties import PropertyFile
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    session = PipelineSession(
        boto_session=boto3.Session(region_name=cfg.region),
        default_bucket=cfg.bucket,
        default_bucket_prefix="pipeline",
    )

    min_gini = ParameterFloat(name="MinGini", default_value=DEFAULT_MIN_GINI)
    max_calibration = ParameterFloat(
        name="MaxAbsCalibrationError", default_value=DEFAULT_MAX_ABS_CALIBRATION_ERROR
    )

    def run_path(*parts: str):
        """S3 location unique to this pipeline run, so runs never overwrite each other."""
        return Join(on="/", values=[f"s3://{cfg.bucket}", "pipeline", "runs",
                                    ExecutionVariables.PIPELINE_EXECUTION_ID, *parts])

    def processor(command: str) -> Processor:
        return Processor(
            role=cfg.role_arn,
            image_uri=image_uri,
            instance_count=1,
            instance_type=cfg.instance_type,
            entrypoint=["python", "-m", f"insurance_pricing.{command}"],
            sagemaker_session=session,
        )

    # ── 1. Prepare: raw CSV -> validated train/val/test folders ──────────────
    step_prepare = ProcessingStep(
        name="Prepare",
        step_args=processor("prepare").run(
            inputs=[ProcessingInput(source=cfg.raw_s3_uri, destination=f"{PROC}/input")],
            outputs=[ProcessingOutput(
                output_name="splits", source=f"{PROC}/output", destination=run_path("splits"),
            )],
            arguments=PREPARE_ARGS,
        ),
    )
    splits_uri = step_prepare.properties.ProcessingOutputConfig.Outputs["splits"].S3Output.S3Uri

    # ── 2. Train: fit the GLM and both XGBoost models ────────────────────────
    estimator = Estimator(
        image_uri=image_uri,
        role=cfg.role_arn,
        instance_count=1,
        instance_type=cfg.instance_type,
        container_entry_point=["python", "-m", "insurance_pricing.train"],
        container_arguments=TRAIN_ARGS,
        output_path=f"s3://{cfg.bucket}/pipeline/models",
        sagemaker_session=session,
    )
    step_train = TrainingStep(
        name="Train",
        step_args=estimator.fit(inputs={"splits": TrainingInput(s3_data=splits_uri)}),
    )
    model_uri = step_train.properties.ModelArtifacts.S3ModelArtifacts

    # ── 3. Evaluate: score the production model on the held-out test split ───
    report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    step_evaluate = ProcessingStep(
        name="Evaluate",
        step_args=processor("evaluate").run(
            inputs=[
                ProcessingInput(source=model_uri, destination=f"{PROC}/model"),
                ProcessingInput(  # only the test folder; evaluation never needs train data
                    source=Join(on="/", values=[splits_uri, "test"]),
                    destination=f"{PROC}/splits/test",
                ),
            ],
            outputs=[ProcessingOutput(
                output_name="evaluation", source=f"{PROC}/evaluation",
                destination=run_path("evaluation"),
            )],
            arguments=EVALUATE_ARGS,
        ),
        property_files=[report],
    )
    evaluation_uri = step_evaluate.properties.ProcessingOutputConfig.Outputs[
        "evaluation"].S3Output.S3Uri

    # ── 4. Register: only reached if the quality gate passes ─────────────────
    # The registry entry records the model files and the evaluation metrics.
    # It is created as PendingManualApproval: a person approves it before use.
    # NOTE: image_uri here is the pipeline image; a serving image is attached when
    # the deployment step is added.
    model = Model(
        image_uri=image_uri,
        model_data=model_uri,
        role=cfg.role_arn,
        sagemaker_session=session,
    )
    step_register = ModelStep(
        name="RegisterModel",
        step_args=model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=cfg.model_package_group,
            approval_status="PendingManualApproval",
            model_metrics=ModelMetrics(model_statistics=MetricsSource(
                s3_uri=Join(on="/", values=[evaluation_uri, "evaluation.json"]),
                content_type="application/json",
            )),
        ),
    )

    # ── Quality gate ─────────────────────────────────────────────────────────
    def metric(model_name: str, name: str) -> JsonGet:
        return JsonGet(step_name=step_evaluate.name, property_file=report,
                       json_path=f"{model_name}.test.{name}")

    step_gate = ConditionStep(
        name="QualityGate",
        conditions=[
            # 1. ranks risk well enough in absolute terms
            ConditionGreaterThanOrEqualTo(left=metric("poisson", "gini"), right=min_gini),
            # 2. total predicted claims are close to actual
            ConditionLessThanOrEqualTo(
                left=metric("poisson", "abs_calibration_error"), right=max_calibration),
            # 3. earns its complexity: at least as good as the GLM benchmark
            ConditionGreaterThanOrEqualTo(
                left=metric("poisson", "gini"), right=metric("glm", "gini")),
        ],
        if_steps=[step_register],
        else_steps=[],
    )

    return Pipeline(
        name=cfg.pipeline_name,
        parameters=[min_gini, max_calibration],
        steps=[step_prepare, step_train, step_evaluate, step_gate],
        sagemaker_session=session,
    )


def read_image_uri(explicit: str | None) -> str:
    if explicit:
        return explicit
    if IMAGE_URI_FILE.exists():
        return IMAGE_URI_FILE.read_text().strip()
    sys.exit("No image URI. Run `python -m deploy.build_image` first, or pass --image-uri.")


def show_status(cfg: DeployConfig) -> None:
    import boto3

    sm = boto3.client("sagemaker", region_name=cfg.region)
    runs = sm.list_pipeline_executions(
        PipelineName=cfg.pipeline_name, SortOrder="Descending", MaxResults=1
    )["PipelineExecutionSummaries"]
    if not runs:
        print("No runs yet.")
        return
    arn = runs[0]["PipelineExecutionArn"]
    detail = sm.describe_pipeline_execution(PipelineExecutionArn=arn)
    print(f"Run {arn.split('/')[-1]}: {detail['PipelineExecutionStatus']}")
    steps = sm.list_pipeline_execution_steps(PipelineExecutionArn=arn, SortOrder="Ascending")
    for step in steps["PipelineExecutionSteps"]:
        line = f"  {step['StepName']:<14} {step['StepStatus']}"
        if step.get("FailureReason"):
            line += f"\n      {step['FailureReason']}"
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image-uri", help="default: the one build_image saved")
    parser.add_argument("--upsert", action="store_true", help="create or update it in SageMaker")
    parser.add_argument("--start", action="store_true", help="start a run (needs --upsert)")
    parser.add_argument("--status", action="store_true", help="show the latest run and exit")
    args = parser.parse_args()

    if args.start and not args.upsert:
        sys.exit("--start needs --upsert, so the run uses the latest definition.")
    cfg = load_config()
    if args.status:
        show_status(cfg)
        return

    image_uri = read_image_uri(args.image_uri)
    pipeline = build_pipeline(cfg, image_uri)
    print(f"Pipeline : {cfg.pipeline_name}")
    print(f"Image    : {image_uri}")
    print(f"Role     : {cfg.role_arn}")
    print(f"Steps    : {' -> '.join(s.name for s in pipeline.steps)}")

    if not args.upsert:
        print("\nDefinition built; nothing sent to AWS. Add --upsert to create it.")
        return
    pipeline.upsert(role_arn=cfg.role_arn)
    print("\nPipeline created/updated in SageMaker.")
    if args.start:
        execution = pipeline.start()
        print(f"Run started: {execution.arn}")
        print("Check progress with: python -m deploy.pipeline --status")


if __name__ == "__main__":
    main()
