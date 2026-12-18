# Insurance Pricing Engine

![CI](https://github.com/ramos-u-diaz/insurance-ai-pricing-engine/actions/workflows/ci.yml/badge.svg)

A motor-insurance **claim-frequency model** taken from a notebook to a tested, containerized
service, with a SageMaker pipeline that trains, evaluates, gates and registers models, and an
approval step before anything is deployed. A Poisson GLM is the actuarial benchmark.

Built on the public French motor third-party liability dataset (freMTPL2freq, ~678k policies).

## What works today

| Area | Status |
|---|---|
| Installable Python package (`src/insurance_pricing`) | Done |
| Single saved pipeline: feature engineering + encoding + model | Done |
| Models: Poisson GLM, XGBoost (Poisson objective, exposure-weighted), original XGBoost baseline | Done |
| Actuarial metrics: Poisson deviance, Gini, calibration by segment | Done |
| Data validation before splitting (`prepare`) | Done |
| FastAPI service with request validation (`/predict`, `/predict/batch`, `/health`, `/model-info`) | Done |
| Streamlit demo that calls the API | Done |
| Tests + GitHub Actions CI (ruff + pytest) | Done |
| Docker images: pipeline steps and drift check, SageMaker endpoint, local API (one Dockerfile, three stages) | Done; builds are run by hand, not in CI |
| SageMaker pipeline: prepare, train, evaluate, quality gate, register as `PendingManualApproval` | Done, run end to end |
| Model Registry with manual approval | Done |
| Deploy an approved version as a live endpoint, test it, tear it down | Done, run end to end |
| Drift monitoring: PSI on inputs and predictions, run as a scheduled SageMaker job, emails on ALERT | Done |
| Model analysis: GLM relativities, GLM vs XGBoost, band fixes, SHAP and permutation importance | Done, see [docs/MODEL_ANALYSIS.md](docs/MODEL_ANALYSIS.md) |
| Severity model, pure premium | **Planned** |

## Results

Held-out test set (101,702 policies), same split for every model. Local run:

| Metric | GLM | XGBoost (baseline) | XGBoost (Poisson) |
|---|---|---|---|
| Poisson deviance (lower is better) | 0.6041 | 0.5898 | **0.5772** |
| Gini, ranking power (higher is better) | 0.2582 | 0.3061 | **0.3399** |
| Predicted vs actual frequency | 0.1007 / 0.1009 | 0.0962 / 0.1009 | 0.1007 / 0.1009 |
| Lowest prediction | 0.0331 | -0.1982 | 0.0076 |

- The Poisson XGBoost ranks risk best and is well calibrated overall.
- The original squared-error model under-predicts total claims by about 5% and can output negative frequencies.
- MAE and RMSE are deliberately not the headline: with about 95% zero-claim policies they reward predicting near zero.
- The same code run inside the SageMaker pipeline gave deviance 0.5773 and Gini 0.3421 for the
  Poisson XGBoost, and 0.6041 / 0.2581 for the GLM. XGBoost is not bit-for-bit reproducible
  across machines, so small differences are expected.
- Single run on one split; differences are directional, not precisely quantified.

## Quick start (local, no cloud account)

Python 3.11+ (developed on 3.12). Windows PowerShell shown; use `source .venv/bin/activate` on macOS/Linux.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,api,app,aws]"

python -m pytest                      # 132 tests, no AWS calls

# Put freMTPL2freq.csv at data/raw/freMTPL2freq.csv (public dataset, e.g. on OpenML)
python -m insurance_pricing.train --data data/raw/freMTPL2freq.csv

python -m uvicorn insurance_pricing.api:app --port 8000     # terminal 1: API (docs at /docs)
python -m streamlit run app.py                              # terminal 2: demo UI
```

Training writes `models/model.joblib` (the Poisson XGBoost pipeline), `models/glm.joblib`,
`metrics.json`, `metadata.json` and calibration tables.

Note: a running container serves the code baked into its image. Rebuild after changing the code.

## Run it on AWS

### Prerequisites (created by hand, once)

These live in the AWS account, not in this repo. The exact commands, including the admin-only
steps for drift monitoring, are in [docs/AWS_SETUP.md](docs/AWS_SETUP.md).

- An S3 bucket named `insurance-pricing-engine-<account-id>-us-east-2`, with the raw file at
  `data/raw/freMTPL2/freMTPL2freq.csv`
- A SageMaker execution role (set `role_name` and `role_path` in `deploy/config.toml`; roles
  created by SageMaker usually sit under `service-role/`)
- A model package group named `InsuranceFrequencyModels`
- AWS credentials on your machine, with permission to use SageMaker, ECR and S3
- Docker Desktop running

Check the setup (read-only): `python -m deploy.preflight`

### The lifecycle, one command per stage

```powershell
python -m deploy.build_image                       # build + push the pipeline image to ECR
python -m deploy.pipeline                          # build the definition, print a summary (changes nothing)
python -m deploy.pipeline --upsert --start         # create/update the pipeline and start a run
python -m deploy.pipeline --status                 # watch the run
```

The run ends with a new version in the model registry, marked `PendingManualApproval`. A person
approves it (console, or `aws sagemaker update-model-package ... --model-approval-status Approved`).
Then:

```powershell
python -m deploy.build_image --target sagemaker    # build + push the serving image
python -m deploy.endpoint up                       # deploy the newest Approved version (5-10 min)
python -m deploy.endpoint test                     # send a sample policy
python -m deploy.endpoint down                     # delete everything it created
```

### Drift monitoring

Drift means the data the model is scoring no longer looks like the data it was trained on.
The check computes the Population Stability Index (PSI) for each input and for the model's
predictions: below 0.10 is OK, 0.10 to 0.25 a warning, above 0.25 an ALERT.

```powershell
# locally, on any two CSVs
python -m insurance_pricing.monitor --reference data/processed/train/train.csv --current recent.csv --model-dir models

# in AWS, as a job (reference = training data behind the newest Approved model)
python -m deploy.monitor_job --current s3://<bucket>/monitoring/incoming/recent.csv

# automatically, every Monday (needs the one-time admin setup in docs/AWS_SETUP.md)
python -m deploy.schedule create
```

The scheduled job reads `monitoring/incoming/latest.csv` in the bucket, so whatever delivers your
recent policies should overwrite that file. An ALERT fails the job on purpose, and a rule emails
you about failed `drift-...` jobs. The report is saved to `monitoring/<job name>/drift_report.json`.

## Model analysis

What the GLM and XGBoost each learned, and where they differ, is written up in
[docs/MODEL_ANALYSIS.md](docs/MODEL_ANALYSIS.md). One command per question (tables and charts go
to `analysis/`; charts need `pip install -e ".[analysis]"`):

```
python -m insurance_pricing.relativities --model-dir models --data data/processed/train/train.csv
python -m insurance_pricing.partial_dependence --model-dir models --data data/processed/train/train.csv
python -m insurance_pricing.buildup --data data/processed/train/train.csv --factor DrivAge_Group
python -m insurance_pricing.interaction --splits-dir data/processed --model-dir models
python -m insurance_pricing.segments --splits-dir data/processed --model-dir models
python -m insurance_pricing.bands --splits-dir data/processed --model-dir models
python -m insurance_pricing.importance --splits-dir data/processed --model-dir models
```

## Repository layout

```
src/insurance_pricing/         runs inside containers; knows nothing about AWS
    features.py   bins, derived features, encoders (single source of truth)
    data.py       validation, loading, target, stratified split, reading/writing split folders
    model.py      the three pipelines + exposure-weighted fit()
    metrics.py    Poisson deviance, Gini, calibration tables
    prepare.py    command: raw CSV in, validated train/val/test folders out
    train.py      command: split folders in, models + metrics out
    evaluate.py   command: model + test split in, evaluation.json out
    monitor.py    command: reference CSV + current CSV in, drift_report.json out (PSI)
    api.py        FastAPI service (also /ping and /invocations for SageMaker)
    serve.py      entry point for the SageMaker endpoint container
    relativities.py, partial_dependence.py, buildup.py, interaction.py, segments.py,
    bands.py, importance.py, plots.py
                  analysis commands (see docs/MODEL_ANALYSIS.md); not used by the pipeline
deploy/                        runs on your laptop; controls AWS; not in the images
    config.toml   names and settings (no account IDs)
    config.py     reads config, looks up the account at run time
    preflight.py  read-only checks before spending money
    build_image.py build and push images to ECR
    pipeline.py   the SageMaker pipeline definition
    endpoint.py   up / test / status / down for the live endpoint
    monitor_job.py run the drift check as a SageMaker processing job
    schedule.py   weekly drift check via EventBridge Scheduler
app.py            Streamlit client for the API
docs/             AWS_SETUP.md: one-time account setup; MODEL_ANALYSIS.md: findings
tests/            pytest suite, including offline tests of the pipeline definition
Dockerfile        stages: base, pipeline, sagemaker, api
notebooks/        original EDA and experiments (historical)
scripts/, pipeline.py, requirements.txt
                  first version, built for SageMaker script mode (superseded; kept for history)
```

## Engineering decisions

Short version here; reasoning in [ARCHITECTURE.md](ARCHITECTURE.md).

- **One saved pipeline** so training, evaluation and serving cannot drift apart.
- **Poisson objective with exposure weights** instead of squared error on a clipped rate.
- **Raw inputs only at the API**; derived features are computed inside the model.
- **Validation at the API boundary** (types, ranges, categories) with clear 422 errors.
- **The package knows nothing about AWS.** Each command reads and writes ordinary folders;
  SageMaker only maps S3 locations to those folders.
- **Custom container image tagged with the git commit**, so every run traces to exact code.
- **Quality gate, then human approval.** The pipeline registers a model only if it passes
  metric checks, and only an approved version can be deployed.
- **Model not baked into the image**; version and metrics exposed at `/model-info`.

Two defects found and fixed along the way, both now covered by regression tests:

1. **Single-row encoding bug.** The original serving code one-hot encoded each request with
   `get_dummies(drop_first=True)`; for one policy that drops every categorical, so Area, fuel
   type and age bands never affected the prediction.
2. **Exposure applied twice** in the notebook GLM (rate target plus a log-exposure offset),
   which inflated predictions about 2x and made the GLM look far worse than it is.

## Roadmap

1. Capture the endpoint's live requests (data capture) so the drift check reads real traffic
2. Run the pipeline on a trigger (new data or drift) instead of by hand
3. Severity model and pure premium (frequency x severity)
4. Build images in CI; create the AWS prerequisites from code
5. Close the rest of the GLM-vs-XGBoost gap: smooth terms, SHAP interaction values

## Notes on cost

Nothing is left running. A pipeline run costs well under a dollar. A live endpoint bills
about $0.12 per hour while it exists, so `python -m deploy.endpoint down` deletes it after
testing. The pipeline definition and registry entries cost nothing to keep.

---

Built by a data scientist with 7+ years in insurance pricing (GLMs for bind, retention and loss
models), moving toward production ML engineering.
