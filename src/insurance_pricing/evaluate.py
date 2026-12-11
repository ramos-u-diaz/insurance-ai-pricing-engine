"""Stage 3: score the trained models on the held-out test split.

    python -m insurance_pricing.evaluate --model-dir models --splits-dir data/processed \
        --output-dir evaluation

Writes evaluation.json. The pipeline's quality gate reads this file, so the
decision to register a model rests on metrics computed independently of the
training step. --model-dir may contain model.tar.gz (what SageMaker's training
step produces) or the extracted files.
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import joblib

from insurance_pricing.data import read_split
from insurance_pricing.train import evaluate as score

MODEL_FILES = {"poisson": "model.joblib", "glm": "glm.joblib"}


def extract_if_needed(model_dir: Path) -> None:
    archive = model_dir / "model.tar.gz"
    if archive.exists():
        # filter="data" refuses unsafe paths; only available on newer Python 3.11+ patch releases
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(archive) as tar:
            tar.extractall(model_dir, **kwargs)


def run(model_dir: str, splits_dir: str, output_dir: str) -> dict:
    model_path = Path(model_dir)
    extract_if_needed(model_path)
    test = read_split(splits_dir, "test")

    results = {}
    for name, filename in MODEL_FILES.items():
        file = model_path / filename
        if file.exists():
            results[name] = {"test": score(joblib.load(file), test)}
    if "poisson" not in results:
        raise FileNotFoundError(f"No {MODEL_FILES['poisson']} found in {model_path}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--splits-dir", default="data/processed")
    parser.add_argument("--output-dir", default="evaluation")
    args = parser.parse_args()
    run(args.model_dir, args.splits_dir, args.output_dir)
