import os

from deploy.build_image import image_tag, uri_file
from insurance_pricing import serve


def test_serve_ignores_sagemakers_serve_argument_and_sets_defaults(monkeypatch):
    import uvicorn

    calls = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.update(args=a, kwargs=k))
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("MODEL_VERSION", raising=False)

    serve.main(["serve"])  # SageMaker starts the container as `<entrypoint> serve`

    assert calls["kwargs"]["port"] == 8080
    assert calls["args"] == ("insurance_pricing.api:app",)
    assert os.environ["MODEL_PATH"] == "/opt/ml/model/model.joblib"


def test_serving_image_gets_its_own_tag_and_uri_file():
    assert image_tag("abc123", "pipeline") == "abc123"
    assert image_tag("abc123", "sagemaker") == "abc123-sagemaker"
    assert uri_file("pipeline").name == ".image_uri"
    assert uri_file("sagemaker").name == ".sagemaker_image_uri"
