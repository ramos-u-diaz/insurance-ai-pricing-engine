# Insurance Pricing Engine

![CI](https://github.com/ramos-u-diaz/insurance-ai-pricing-engine/actions/workflows/ci.yml/badge.svg)

A motor-insurance **claim-frequency model** taken from a notebook to a tested, containerizable
service: one saved scikit-learn pipeline, a validated REST API, and a Streamlit demo, with a
Poisson GLM as the actuarial benchmark.

Built on the public French motor third-party liability dataset (freMTPL2freq, ~678k policies).

## What works today

| Area | Status |
|---|---|
| Installable Python package (`src/insurance_pricing`) | Done |
| Single saved pipeline: feature engineering + encoding + model | Done |
| Models: Poisson GLM, XGBoost (Poisson objective, exposure-weighted), original XGBoost baseline | Done |
| Actuarial metrics: Poisson deviance, Gini, calibration by segment | Done |
| FastAPI service with request validation (`/predict`, `/predict/batch`, `/health`, `/model-info`) | Done |
| Streamlit demo that calls the API (no cloud account needed) | Done |
| Tests + GitHub Actions CI (ruff + pytest) | Done |
| `Dockerfile` for the API | Written; image build not yet part of CI |
| SageMaker pipeline, quality gate, model registry, monitoring | **Planned** (see roadmap) |
| Severity model, pure premium, GLM relativities | **Planned** |

## Results

Held-out test set (101,702 policies), same split for every model:

| Metric | GLM | XGBoost (baseline) | XGBoost (Poisson) |
|---|---|---|---|
| Poisson deviance (lower is better) | 0.6041 | 0.5898 | **0.5772** |
| Gini, ranking power (higher is better) | 0.2582 | 0.3061 | **0.3399** |
| Predicted vs actual frequency | 0.1007 / 0.1009 | 0.0962 / 0.1009 | 0.1007 / 0.1009 |
| Lowest prediction | 0.0331 | -0.1982 | 0.0076 |

- The Poisson XGBoost ranks risk best and is well calibrated overall.
- The original squared-error model under-predicts total claims by about 5% and can output negative frequencies.
- MAE and RMSE are deliberately not the headline: with ~90% zero-claim policies they reward predicting near zero.
- Single run on one split; differences are directional, not precisely quantified.

## Quick start

Python 3.10+ (developed on 3.12). Windows PowerShell shown; use `source .venv/bin/activate` on macOS/Linux.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,api,app]"

python -m pytest                      # 70 tests

# Put freMTPL2freq.csv at data/raw/freMTPL2freq.csv (public dataset, e.g. on OpenML)
python -m insurance_pricing.train --data data/raw/freMTPL2freq.csv

python -m uvicorn insurance_pricing.api:app --port 8000     # terminal 1: API (docs at /docs)
python -m streamlit run app.py                              # terminal 2: demo UI
```

Training writes `models/model.joblib` (the Poisson XGBoost pipeline), `models/glm.joblib`,
`metrics.json`, `metadata.json` and calibration tables.

Container (optional; mounts the trained model at run time):

```powershell
docker build -t insurance-pricing-api .
docker run -p 8000:8000 -v "${PWD}/models:/app/models" insurance-pricing-api
```

Note: a running container serves the code baked into its image. Rebuild after changing the code.

## Repository layout

```
src/insurance_pricing/
    features.py   bins, derived features, encoders (single source of truth)
    data.py       load, target, stratified split
    model.py      the three pipelines + exposure-weighted fit()
    metrics.py    Poisson deviance, Gini, calibration tables
    train.py      CLI: train all models, compare, save artifacts
    api.py        FastAPI service
app.py            Streamlit client for the API
tests/            pytest suite (features, models, metrics, API, app)
Dockerfile        API image (model mounted at run time)
notebooks/        original EDA and experiments (historical)
scripts/, pipeline.py, requirements.txt
                  first version, built for SageMaker script mode (being replaced)
```

## Engineering decisions

Short version here; reasoning in [ARCHITECTURE.md](ARCHITECTURE.md).

- **One saved pipeline** so training, evaluation and serving cannot drift apart.
- **Poisson objective with exposure weights** instead of squared error on a clipped rate.
- **Raw inputs only at the API**; derived features are computed inside the model.
- **Validation at the API boundary** (types, ranges, categories) with clear 422 errors.
- **Model not baked into the image**; version and metrics exposed at `/model-info`.

Two defects found and fixed along the way, both now covered by regression tests:

1. **Single-row encoding bug.** The original serving code one-hot encoded each request with
   `get_dummies(drop_first=True)`; for one policy that drops every categorical, so Area, fuel
   type and age bands never affected the prediction.
2. **Exposure applied twice** in the notebook GLM (rate target plus a log-exposure offset),
   which inflated predictions about 2x and made the GLM look far worse than it is.

## Roadmap

1. SageMaker pipeline as a thin wrapper around this package, config-driven, with a
   metric-based quality gate before registering a model
2. Model Registry with approval and versioned deployment, plus drift monitoring and teardown scripts
3. GLM relativities and factor curves; partial dependence and SHAP for the XGBoost model
4. Severity model and pure premium (frequency x severity)

## Notes on cost

No AWS resources are currently running. The first version of this project ran on SageMaker
(pipeline, endpoint, Model Monitor) and was torn down to avoid idle charges; the local stack
above needs no cloud account.

---

Built by a data scientist with 7+ years in insurance pricing (GLMs for bind, retention and loss
models), moving toward production ML engineering.
