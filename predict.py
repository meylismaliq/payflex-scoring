"""
predict.py — batch scoring CLI.

    python predict.py --model model.joblib --data current_data.csv
                      [--output predictions.csv] [--threshold 0.5]

Treats the input as *unlabelled* applicants — no target derivation. Output columns:
row_index, default_probability, predicted_default. Exit 0 / 1.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from artifact import ModelArtifact
from preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, validate_schema


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score unlabelled applicants with a model.")
    p.add_argument("--model", required=True, help="Path to the model artifact.")
    p.add_argument("--data", required=True, help="Path to CSV of applicants to score.")
    p.add_argument("--output", default="predictions.csv", help="Path for predictions CSV.")
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    print(f"Loading artifact from {args.model} ...")
    artifact = ModelArtifact.load(args.model)

    print(f"Loading applicants from {args.data} ...")
    df = pd.read_csv(args.data)
    validate_schema(df)  # no label derivation — just confirm required features exist
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    proba = artifact.pipeline.predict_proba(X)[:, 1]
    predictions = pd.DataFrame(
        {
            "row_index": range(len(df)),
            "default_probability": proba,
            "predicted_default": (proba >= args.threshold).astype(int),
        }
    )
    predictions.to_csv(args.output, index=False)
    print(
        f"Scored {len(predictions)} applicants "
        f"(threshold={args.threshold}); wrote {args.output}."
    )


def main(argv=None) -> int:
    try:
        run(parse_args(argv))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
