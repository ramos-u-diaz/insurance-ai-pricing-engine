"""Stage 1: raw CSV in, validated train/val/test folders out.

    python -m insurance_pricing.prepare --input data/raw --output-dir data/processed

--input may be the CSV itself or a folder containing freMTPL2freq.csv (which is
how SageMaker presents an S3 object to a processing job). No AWS code here:
it only reads and writes ordinary folders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from insurance_pricing.data import SPLIT_NAMES, load_raw, split, write_splits

RAW_FILENAME = "freMTPL2freq.csv"


def run(input_path: str, output_dir: str) -> dict:
    source = Path(input_path)
    csv_path = source / RAW_FILENAME if source.is_dir() else source
    print(f"Reading {csv_path} ...")
    df = load_raw(csv_path)  # validates; raises on bad data

    splits = dict(zip(SPLIT_NAMES, split(df), strict=True))
    write_splits(splits, output_dir)

    summary = {
        name: {
            "rows": len(part),
            "claim_rate": round(float((part["ClaimNb"] > 0).mean()), 4),
            "frequency": round(float(part["ClaimNb"].sum() / part["Exposure"].sum()), 4),
        }
        for name, part in splits.items()
    }
    (Path(output_dir) / "prepare_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    run(args.input, args.output_dir)
