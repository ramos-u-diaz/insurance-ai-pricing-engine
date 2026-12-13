# One Dockerfile, two images (two "stages"):
#
#   docker build --target pipeline -t insurance-pricing-pipeline .   # SageMaker pipeline steps
#   docker build --target sagemaker -t insurance-pricing-serve .     # SageMaker endpoint
#   docker build -t insurance-pricing-api .                          # serving API (default: last stage)
#
# The model file is NOT baked in; it is mounted (or pulled) at run time.

# ── Shared base: Python + the package and its core dependencies ──────────────
FROM python:3.12-slim AS base

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# ── Pipeline image: SageMaker runs each step as `python -m insurance_pricing...` ─
# Runs as root on purpose: SageMaker mounts /opt/ml/processing folders that a
# non-root user may not be able to write to.
FROM base AS pipeline

# ── SageMaker endpoint image: same app, but speaks SageMaker's /ping + /invocations
# on port 8080. The model is NOT baked in: SageMaker unpacks it into /opt/ml/model.
FROM base AS sagemaker

RUN pip install --no-cache-dir ".[api]"
RUN useradd --create-home appuser
USER appuser

EXPOSE 8080
ENTRYPOINT ["python", "-m", "insurance_pricing.serve"]

# ── API image (default target): adds FastAPI and runs as a non-root user ─────
FROM base AS api

RUN pip install --no-cache-dir ".[api]"
RUN useradd --create-home appuser
USER appuser

ENV MODEL_PATH=/app/models/model.joblib \
    MODEL_VERSION=local

EXPOSE 8000
CMD ["uvicorn", "insurance_pricing.api:app", "--host", "0.0.0.0", "--port", "8000"]
