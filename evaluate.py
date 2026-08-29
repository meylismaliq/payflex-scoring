"""
evaluate.py — evaluation CLI.

    python evaluate.py --model model.joblib --data current_data.csv
                       [--output eval_report.json] [--threshold 0.5]

Load artifact -> derive target -> predict -> report AUC-ROC, AUC-PR, F1, precision,
recall, and confusion matrix. Optionally write a JSON report. Exit 0 / 1.
"""

from __future__ import annotations

import argparse
import json
import sys

from artifact import ModelArtifact
from metrics import compute_metrics, format_metrics
from preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    derive_target,
    load_data,
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a PayFlex model on labelled data.")
    p.add_argument("--model", required=True, help="Path to the model artifact.")
    p.add_argument("--data", required=True, help="Path to labelled CSV to evaluate on.")
    p.add_argument("--output", default=None, help="Optional path to write a JSON report.")
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    print(f"Loading artifact from {args.model} ...")
    artifact = ModelArtifact.load(args.model)

    print(f"Loading evaluation data from {args.data} ...")
    df = load_data(args.data)
    y_true = derive_target(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    y_proba = artifact.pipeline.predict_proba(X)[:, 1]
    metrics = compute_metrics(y_true, y_proba, threshold=args.threshold)

    print(f"\nEvaluation metrics (threshold={args.threshold}):")
    print(format_metrics(metrics))

    if args.output:
        report = {
            "model_trained_at": artifact.metadata.trained_at,
            "data": args.data,
            "metrics": metrics,
        }
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nWrote JSON report to {args.output}.")


def main(argv=None) -> int:
    try:
        run(parse_args(argv))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
