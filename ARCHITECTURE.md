# Architecture

How the pieces fit, and why they are built this way.
For setup and results see the [README](README.md).

## Overview

```mermaid
flowchart LR
    RAW[(S3: raw CSV)] --> PREP[Prepare<br/>validate + split]
    PREP --> TRAIN[Train<br/>GLM + 2 XGBoost]
    TRAIN --> EVAL[Evaluate<br/>test-set metrics]
    EVAL --> GATE{Quality gate}
    GATE -- fail --> STOP[Stop: nothing registered]
    GATE -- pass --> REG[(Model Registry<br/>PendingManualApproval)]
    REG --> APPROVE[Person approves]
    APPROVE --> EP[SageMaker endpoint<br/>/ping + /invocations]
    EP --> CLIENT[Any client]
    TIMER[Weekly schedule] --> DRIFT[Drift check job<br/>PSI vs training data]
    REG -.-> DRIFT
    DRIFT -- ALERT --> MAIL[Email alert]
```

Training, evaluation and serving share one package, `insurance_pricing`. Between stages, the
only thing that moves is files: folders of CSVs, a model archive, a JSON report.

## Two kinds of code

| | `src/insurance_pricing/` | `deploy/` |
|---|---|---|
| Job | Does the work: validate, train, evaluate, serve | Controls AWS: build images, define the pipeline, start and stop things |
| Runs | Inside containers (SageMaker, Docker, your laptop) | On your laptop |
| In the images | Yes | No (`.dockerignore` excludes it) |
| Knows about AWS | No | Yes |

The package works the same on a laptop, in CI and in SageMaker. `deploy/` is the remote control.

## Components

| Component | Responsibility |
|---|---|
| `features.py` | Bin edges and labels, derived columns, fixed category lists, one-hot encoders. Nothing else defines these |
| `data.py` | Raw-data validation, frequency target, stratified split, reading and writing the split folders |
| `model.py` | Builds three pipelines (`poisson`, `glm`, `baseline`) and the exposure-weighted `fit()` |
| `metrics.py` | Exposure-aware Poisson deviance, normalized Gini, actual-vs-predicted tables |
| `prepare.py` | Command: raw CSV (or folder) in, validated split folders and a summary out |
| `train.py` | Command: split folders in, trains all models on the same split, saves artifacts |
| `evaluate.py` | Command: model archive and test split in, `evaluation.json` out |
| `monitor.py` | Command: reference CSV and current CSV in, `drift_report.json` out |
| `api.py` | Loads the saved pipeline once, validates requests, returns predictions |
| `serve.py` | Starts the API on port 8080 for a SageMaker endpoint |
| `app.py` | UI only: sends 7 raw fields, renders the response. No model logic |

`prepare`, `train` and `evaluate` are entry points (`python -m insurance_pricing.<name>`), and
so is the API (via uvicorn). Everything else is a library they call.

## The SageMaker layer

Each pipeline step is a fresh machine that starts our image and runs one command. SageMaker's
only job is to copy S3 data into the folders the command reads and copy its output folders back.

| Step | Command | Reads | Writes |
|---|---|---|---|
| Prepare | `insurance_pricing.prepare` | raw CSV | `train/`, `val/`, `test/` folders |
| Train | `insurance_pricing.train` | the split folders | `model.joblib`, `glm.joblib`, `metrics.json`, `metadata.json` (zipped by SageMaker into `model.tar.gz`) |
| Evaluate | `insurance_pricing.evaluate` | `model.tar.gz`, the `test` split only | `evaluation.json` |
| QualityGate | none | `evaluation.json` | pass or fail |
| RegisterModel | none | model archive, `evaluation.json` | a registry version, `PendingManualApproval` |

Steps are ordered because each takes the previous step's output location as input. The gate
reads numbers from `evaluation.json`. All outputs for a run go under `pipeline/runs/<execution id>/`
so runs never overwrite each other.

The quality gate (thresholds are pipeline parameters, overridable per run):

1. Poisson Gini is at least 0.30
2. Absolute calibration error is at most 0.05
3. Poisson Gini is at least the GLM's Gini (the complex model has to beat the benchmark)

## Images

One `Dockerfile`, several stages built from a shared `base` (Python plus the installed package):

| Stage | Used for | Notes |
|---|---|---|
| `pipeline` | The three pipeline steps | Runs as root so it can write to the folders SageMaker mounts |
| `sagemaker` | The live endpoint | Adds FastAPI, runs as a non-root user, starts `serve.py` on port 8080 |
| `api` | Local API container | Default stage; port 8000 |

Images are tagged with the git commit (with `-dirty` if there are uncommitted changes, and a
`-sagemaker` suffix on the serving image), so a registry version traces to exact code. An ECR
lifecycle rule keeps only the newest few images.

SageMaker endpoints reject the newer OCI image format that Docker Desktop writes by default
(`Unsupported manifest media type application/vnd.oci.image.manifest.v1+json`).
`build_image.py` pushes with `oci-mediatypes=false` to get the Docker format.

## Registry, approval and deployment

- Every passing pipeline run adds a version to the `InsuranceFrequencyModels` group as
  `PendingManualApproval`, with the evaluation metrics attached.
- A person approves a version. This is the governance step: the gate checks numbers, the
  approver checks everything numbers do not show.
- `deploy/endpoint.py up` deploys only an `Approved` version: it reads the model files location
  from the registry entry, pairs it with the serving image, and creates a SageMaker model,
  endpoint config and endpoint. `down` deletes all three.
- The model is not baked into the serving image. SageMaker unpacks `model.tar.gz` into
  `/opt/ml/model`, and the container reports the registry version at `/model-info`.

## Drift monitoring

Drift is a question about inputs: does what the model is being asked to score still look like
what it was trained on? It is separate from retraining. It tells you when to look, and it needs
no claims data, so it can run the week the book changes.

- `monitor.py` computes PSI (Population Stability Index) per input feature, and on the model's
  predictions. Bins come from the reference data's deciles; categories are compared by share.
  PSI below 0.10 is OK, 0.10 to 0.25 WARN, above 0.25 ALERT.
- The reference is the training split behind the newest Approved registry version, so the check
  always compares against what the live model actually learned from. Scoring both sets with the
  model catches shifts in the shape of the output that a comparison of averages misses.
- `deploy/monitor_job.py` runs the same command as a SageMaker Processing job on the pipeline
  image (a temporary machine; nothing runs between checks). It never calls the live endpoint.
- `deploy/schedule.py` creates an EventBridge Scheduler rule that starts that job weekly against
  `monitoring/incoming/latest.csv`. The schedule stores the model and reference it was created
  with, so it is re-created after approving a new version.
- **Alerting:** an ALERT makes the job exit with an error, SageMaker marks it Failed, and an
  EventBridge rule on failed `drift-...` jobs publishes to an SNS topic that emails you. A crashed
  job raises the same alert. The report is uploaded even when the job fails.
- Retraining triggers are separate: a schedule, drift, or worse predicted-vs-actual once claims
  have developed. PSI cannot say the model is wrong, only that its inputs have moved.

Setup that needs admin permissions (the scheduler's role, the SNS topic and rule) is documented in
[docs/AWS_SETUP.md](docs/AWS_SETUP.md). The laptop user is deliberately not allowed to create roles.

## The saved pipeline

```
raw policy (7 fields)
  -> add_features        age bands, bonus-malus bands, High_Power, Log_Density
  -> encode              one-hot with fixed category lists
  -> model               XGBoost (Poisson) or Poisson GLM
  -> expected claims per year
```

It is serialized as one object, so a prediction needs only the raw policy. The API, the tests and
the training script all call `pipeline.predict(...)`.

## Design decisions

**Single source of truth for features.** The first version re-implemented encoding in the
training script, the evaluation script and the inference script, and again in the UI. Any
difference silently changes predictions. Now there is one definition, imported everywhere.

**Fixed category lists in the encoder.** `get_dummies` infers columns from whatever data it sees,
so a single-row request produced different columns than training (and dropped all categoricals).
The encoder is given the full category lists up front and ignores unknown values, so one policy
encodes exactly like a million.

**Poisson objective with exposure weights.** The target is claims per year, weighted by the time
each policy was insured. This is equivalent to modeling claim counts with a log-exposure offset,
the standard GLM formulation. It keeps predictions positive and calibrated. The original
squared-error model on a clipped rate under-predicted total claims by about 5%.

**GLM as a benchmark, not an afterthought.** A Poisson GLM (unpenalized, banded factors) is the
industry reference point. XGBoost has to justify its complexity against it on the same split and
metrics, and the quality gate enforces it. The GLM also produces relativities; what the two models
learned, and where they differ, is in docs/MODEL_ANALYSIS.md.

**Metrics chosen for the problem.** With roughly 95% zero-claim policies, MAE and RMSE favor
models that predict near zero. Poisson deviance (overall fit), Gini (ranking) and calibration
(does predicted add up to actual) answer the questions pricing actually asks.

**Commands read and write folders.** The commands take paths for their inputs and outputs and
know nothing about S3 or SageMaker. That keeps them testable on a laptop and lets SageMaker map
S3 to folders on its side.

**Validate before splitting.** `prepare` stops on bad raw data (missing columns, nulls,
non-positive exposure, unknown categories) so a bad file fails in the first step, not after training.

**Raw inputs only at the API boundary.** Clients cannot send derived features such as age bands;
the request is rejected. This removes a whole class of client/model disagreement.

**Validation at the boundary.** Pydantic enforces types, ranges and allowed categories. Bad input
gets a 422 with a specific message instead of a silent wrong score.

**Fail at startup.** If the model file is missing the service refuses to start, rather than
running without a model. `metadata.json` records training library versions and the API warns on a mismatch.

**No account IDs in the repo.** The AWS account is looked up from your credentials at run time,
and names live in `config.toml`.

## Testing and CI

| Layer | What is checked |
|---|---|
| Features | Every bin boundary, encoder behavior for single rows, unknown categories, out-of-range values |
| Models | Positive predictions, single row equals batch, save/load round trip, portfolio calibration |
| Metrics | Gini and deviance on known cases, calibration tables |
| Stage commands | `prepare` and `evaluate` on small synthetic data; raw-data validation rules |
| API | Valid and invalid requests, batch limits, SageMaker routes, startup failure without a model |
| App | Headless run against a fake API: success, validation error, API down, outdated API |
| Drift | PSI on identical, resampled and shifted data; category shifts; prediction drift; report file |
| Deploy | Config, role ARN, build command format, registry version selection, drift job request, schedule policies (fake AWS client) |
| Pipeline | The definition builds offline with the right steps, gate and approval status; no run on import |

All run on small synthetic data with no AWS calls, so CI needs no dataset and no cloud access.
GitHub Actions runs `ruff` and `pytest` on every push and pull request.

Tests with a fake AWS client prove our logic but not AWS's behavior. The image-format error above
only appeared on a real `CreateModel` call. Those checks are done by hand for now.

Regression tests exist for the two real defects found during the refactor (single-row encoding,
double-counted exposure).

## Status and roadmap

| Item | Status |
|---|---|
| Package, pipelines, metrics, tests, CI | Done |
| API, Streamlit client | Done |
| SageMaker pipeline with quality gate | Done, run end to end |
| Model registry with approval | Done |
| Endpoint deployed from the registry, tested, torn down | Done |
| Image builds in CI | Not yet (run by hand) |
| AWS prerequisites (bucket, role, registry group) as code | Not yet (created by hand) |
| Scheduled or triggered pipeline runs (retraining) | Planned |
| Drift monitoring: scheduled job, report, email alert | Done, tested end to end |
| Endpoint data capture feeding the drift check | Not yet (the check reads a file in S3) |
| Relativities, partial dependence, SHAP | Planned |
| Severity model and pure premium | Planned |

### Legacy code

`scripts/`, `pipeline.py` and `requirements.txt` are the first version, written for SageMaker
script mode (container paths like `/opt/ml/...`, runtime `pip install`, hardcoded account and
bucket). They are superseded by `src/insurance_pricing/` and `deploy/` and kept for history.
The first version's SageMaker resources were deleted to avoid idle cost.
