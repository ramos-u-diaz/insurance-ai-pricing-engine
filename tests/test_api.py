import json

import joblib
import pytest
from fastapi.testclient import TestClient

from insurance_pricing.api import MAX_BATCH, app
from insurance_pricing.data import add_target
from insurance_pricing.model import build_pipeline, fit

VALID = {
    "DrivAge": 40, "VehAge": 5, "VehPower": 6, "BonusMalus": 60,
    "Area": "C", "VehGas": "Regular", "Density": 1500,
}


@pytest.fixture(scope="module")
def client(raw_df, tmp_path_factory):
    model_path = tmp_path_factory.mktemp("model") / "model.joblib"
    pipe = fit(build_pipeline("poisson", n_estimators=30, max_depth=4), add_target(raw_df))
    joblib.dump(pipe, model_path)
    (model_path.parent / "metrics.json").write_text(
        json.dumps({"poisson": {"test": {"gini": 0.3}}, "glm": {"test": {"gini": 0.2}}})
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_PATH", str(model_path))
        mp.setenv("MODEL_VERSION", "test-1")
        with TestClient(app) as c:  # entering the context runs startup (model load)
            yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test-1"}


def test_model_info_returns_production_model_metrics(client):
    body = client.get("/model-info").json()
    assert body["model_version"] == "test-1"
    assert body["metrics"] == {"test": {"gini": 0.3}}  # the poisson entry only
    assert body["metadata"] is None  # no metadata.json in this fixture


def test_predict_returns_positive_rate_and_version(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["expected_claims_per_year"] > 0
    assert body["model_version"] == "test-1"


def test_predict_responds_to_area(client):
    """End to end through the API: the legacy endpoint scored every Area alike."""
    low = client.post("/predict", json={**VALID, "Area": "A"}).json()
    high = client.post("/predict", json={**VALID, "Area": "F"}).json()
    assert high["expected_claims_per_year"] > low["expected_claims_per_year"]


def test_batch_matches_single(client):
    policies = [{**VALID, "Area": a} for a in "ABCDEF"]
    batch = client.post("/predict/batch", json={"policies": policies}).json()
    singles = [client.post("/predict", json=p).json()["expected_claims_per_year"]
               for p in policies]
    assert batch["expected_claims_per_year"] == pytest.approx(singles, rel=1e-5)


@pytest.mark.parametrize(
    "bad",
    [
        {"DrivAge": 5},              # below minimum age
        {"BonusMalus": 500},         # above range
        {"Area": "Z"},               # unknown category
        {"VehGas": "Electric"},      # unknown category
        {"DrivAge": "forty"},        # wrong type
        {"DrivAge_Group": "18-25"},  # derived field supplied by the caller
    ],
)
def test_invalid_input_is_rejected_with_422(client, bad):
    assert client.post("/predict", json={**VALID, **bad}).status_code == 422


def test_missing_field_is_rejected(client):
    incomplete = {k: v for k, v in VALID.items() if k != "BonusMalus"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"policies": []}).status_code == 422
    too_many = {"policies": [VALID] * (MAX_BATCH + 1)}
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_service_fails_to_start_without_a_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with pytest.raises(FileNotFoundError), TestClient(app):
        pass


# ── SageMaker serving contract ───────────────────────────────────────────────
def test_ping_for_sagemaker(client):
    assert client.get("/ping").status_code == 200


def test_invocations_matches_batch(client):
    body = {"policies": [VALID, {**VALID, "Area": "F"}]}
    a = client.post("/invocations", json=body).json()
    b = client.post("/predict/batch", json=body).json()
    assert a == b
    assert len(a["expected_claims_per_year"]) == 2
