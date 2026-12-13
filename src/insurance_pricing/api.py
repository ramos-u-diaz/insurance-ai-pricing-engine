"""FastAPI service that serves the saved pricing pipeline.

    uvicorn insurance_pricing.api:app --port 8000

Config comes from environment variables (nothing is hardcoded):
    MODEL_PATH      path to the saved pipeline   (default: models/model.joblib)
    MODEL_VERSION   label returned with every prediction (default: "local")

The saved pipeline contains feature engineering + encoding + model, so this
service only validates the request and calls pipeline.predict().
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import sklearn
import xgboost
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("insurance_pricing.api")

MAX_BATCH = 1000


# ── Request / response schemas (pydantic validates every request) ────────────
class Policy(BaseModel):
    """Raw policy inputs. Derived features are computed inside the model."""

    model_config = ConfigDict(extra="forbid")  # reject unexpected fields loudly

    DrivAge: int = Field(ge=18, le=100)
    VehAge: int = Field(ge=0, le=100)
    VehPower: int = Field(ge=4, le=15)
    BonusMalus: int = Field(ge=50, le=230)
    Area: Literal["A", "B", "C", "D", "E", "F"]
    VehGas: Literal["Regular", "Diesel"]
    Density: int = Field(ge=1, le=30000)


class Prediction(BaseModel):
    expected_claims_per_year: float
    model_version: str


class BatchRequest(BaseModel):
    policies: list[Policy] = Field(min_length=1, max_length=MAX_BATCH)


class BatchPrediction(BaseModel):
    expected_claims_per_year: list[float]
    model_version: str


# ── Startup: load the model once ─────────────────────────────────────────────
def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _check_versions(model_dir: Path) -> None:
    """Warn if this environment differs from the one that trained the model."""
    meta_path = model_dir / "metadata.json"
    if not meta_path.exists():
        logger.warning("No metadata.json next to the model; cannot check library versions")
        return
    trained = json.loads(meta_path.read_text())
    here = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    for lib, version in here.items():
        if trained.get(lib) != version:
            logger.warning(
                "%s version mismatch: model trained with %s, serving with %s",
                lib, trained.get(lib), version,
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", "models/model.joblib"))
    # If the file is missing this raises, the service fails to start, and the
    # container exits - better than serving with no model.
    app.state.model = joblib.load(path)
    app.state.version = os.environ.get("MODEL_VERSION", "local")
    # Optional files written by train.py next to the model
    metrics = _load_json(path.parent / "metrics.json") or {}
    app.state.metrics = metrics.get("poisson")  # the production model's metrics
    app.state.metadata = _load_json(path.parent / "metadata.json")
    _check_versions(path.parent)
    logger.info("Loaded model from %s (version %s)", path, app.state.version)
    yield


app = FastAPI(title="Insurance Frequency Pricing API", lifespan=lifespan)


def _score(request: Request, policies: list[Policy]) -> list[float]:
    frame = pd.DataFrame([p.model_dump() for p in policies])
    return [float(x) for x in request.app.state.model.predict(frame)]


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health(request: Request) -> dict:
    """Liveness check: load balancers and orchestrators poll this."""
    return {"status": "ok", "model_version": request.app.state.version}


@app.get("/model-info")
def model_info(request: Request) -> dict:
    """What is being served: version, evaluation metrics, training environment."""
    return {
        "model_version": request.app.state.version,
        "metrics": request.app.state.metrics,
        "metadata": request.app.state.metadata,
    }


@app.post("/predict", response_model=Prediction)
def predict(policy: Policy, request: Request) -> Prediction:
    (rate,) = _score(request, [policy])
    return Prediction(expected_claims_per_year=rate, model_version=request.app.state.version)


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(body: BatchRequest, request: Request) -> BatchPrediction:
    return BatchPrediction(
        expected_claims_per_year=_score(request, body.policies),
        model_version=request.app.state.version,
    )


# ── SageMaker serving contract ───────────────────────────────────────────────
# A SageMaker endpoint talks to its container through exactly two routes on
# port 8080: GET /ping (is it ready?) and POST /invocations (score this).
@app.get("/ping")
def ping(request: Request) -> dict:
    return health(request)


@app.post("/invocations", response_model=BatchPrediction)
def invocations(body: BatchRequest, request: Request) -> BatchPrediction:
    """Same input and output as /predict/batch: {"policies": [...]}."""
    return predict_batch(body, request)
