"""Entry point for the SageMaker endpoint container.

SageMaker starts the serving container as `<entrypoint> serve`, so this accepts
(and ignores) that extra word, then runs the same FastAPI app on port 8080.
The endpoint unpacks model.tar.gz into /opt/ml/model before we start.
"""
from __future__ import annotations

import argparse
import os


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the pricing model for SageMaker")
    parser.add_argument("--port", type=int, default=8080)
    args, _ignored = parser.parse_known_args(argv)  # _ignored holds SageMaker's "serve"

    os.environ.setdefault("MODEL_PATH", "/opt/ml/model/model.joblib")
    os.environ.setdefault("MODEL_VERSION", "sagemaker")

    import uvicorn

    uvicorn.run("insurance_pricing.api:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
