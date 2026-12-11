# Architecture

How the pieces fit, and why they are built this way.
For setup and results see the [README](README.md).

## Overview

```mermaid
flowchart LR
    CSV[freMTPL2freq.csv] --> TRAIN[train.py<br/>load, split, fit, evaluate]
    TRAIN --> ART[(models/<br/>model.joblib, glm.joblib,<br/>metrics.json, metadata.json)]
    ART --> API[FastAPI service<br/>api.py]
    API --> UI[Streamlit app<br/>app.py]
    API --> OTHER[Any other client]
```

Training and serving share one package, `insurance_pricing`. The only things that cross from
training to serving are files in `models/`.

## Components

| Component | Responsibility |
|---|---|
| `features.py` | Bin edges and labels, derived columns, fixed category lists, one-hot encoders. Nothing else defines these |
| `data.py` | Reads the CSV, builds the frequency target, stratified train/val/test split |
| `model.py` | Builds three pipelines (`poisson`, `glm`, `baseline`) and the exposure-weighted `fit()` |
| `metrics.py` | Exposure-aware Poisson deviance, normalized Gini, actual-vs-predicted tables |
| `train.py` | Command-line entry point: trains all models on the same split, prints a comparison, saves artifacts |
| `api.py` | Loads the saved pipeline once, validates requests, returns predictions |
| `app.py` | UI only: sends 7 raw fields, renders the response. No model logic |

Entry points are `train.py` (`python -m insurance_pricing.train`) and `api.py` (via uvicorn).
Everything else is a library they call.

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
metrics. The GLM also produces relativities, planned as the next analysis.

**Metrics chosen for the problem.** With roughly 90% zero-claim policies, MAE and RMSE favor
models that predict near zero. Poisson deviance (overall fit), Gini (ranking) and calibration
(does predicted add up to actual) answer the questions pricing actually asks.

**Raw inputs only at the API boundary.** Clients cannot send derived features such as age bands;
the request is rejected. This removes a whole class of client/model disagreement.

**Validation at the boundary.** Pydantic enforces types, ranges and allowed categories. Bad input
gets a 422 with a specific message instead of a silent wrong score.

**Model is not baked into the container.** The image holds code and dependencies; the model file
is mounted (later: pulled from a registry). One image can serve any model version, and
`/model-info` reports which one. `metadata.json` records training library versions and the API
warns on a mismatch.

**Fail at startup.** If the model file is missing the service refuses to start, rather than
running without a model.

## Testing and CI

| Layer | What is checked |
|---|---|
| Features | Every bin boundary, encoder behavior for single rows, unknown categories, out-of-range values |
| Models | Positive predictions, single row equals batch, save/load round trip, portfolio calibration |
| Metrics | Gini and deviance on known cases, calibration tables |
| API | Valid and invalid requests, batch limits, startup failure without a model |
| App | Headless run against a fake API: success, validation error, API down, outdated API |

All run on small synthetic data, so CI needs no dataset and no cloud access. GitHub Actions runs
`ruff` and `pytest` on every push and pull request.

Regression tests exist for the two real defects found during the refactor (single-row encoding,
double-counted exposure).

## Status and roadmap

| Item | Status |
|---|---|
| Package, pipelines, metrics, tests, CI | Done |
| API, Streamlit client | Done |
| Docker image build in CI | Not yet |
| SageMaker pipeline with quality gate | Planned |
| Model registry with approval | Planned |
| Drift monitoring | Planned |
| Relativities, partial dependence, SHAP | Planned |
| Severity model and pure premium | Planned |

### Legacy code

`scripts/`, `pipeline.py` and `requirements.txt` are the first version, written for SageMaker
script mode (container paths like `/opt/ml/...`, runtime `pip install`, hardcoded account and
bucket). They are kept for history and will be replaced by thin wrappers that call this package.
The first version's SageMaker resources were deleted to avoid idle cost.
