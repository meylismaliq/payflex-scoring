"""
train.py — training CLI.

    python train.py --data reference_data.csv --output model.joblib
                    [--test-size 0.2] [--seed 42]
                    [--n-estimators 300] [--max-depth 4] [--learning-rate 0.05]

Load -> derive target -> stratified split -> fit on train -> report validation metrics
(AUC-ROC, AUC-PR, F1) -> save a versioned artifact. Exit 0 on success, 1 on any error.
"""

from __future__ import annotations

import argparse
import sys

import sklearn
from sklearn.model_selection import train_test_split

from artifact import ArtifactMetadata, ModelArtifact, utc_now_iso
from metrics import compute_metrics, format_metrics
from preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_full_pipeline,
    derive_target,
    load_data,
)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the PayFlex default-risk model.")
    p.add_argument("--data", required=True, help="Path to training CSV.")
    p.add_argument("--output", required=True, help="Path to write the model artifact.")
    p.add_argument("--test-size", type=float, default=0.2, help="Validation fraction.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--n-estimators", type=int, default=300, help="Boosting iterations.")
    p.add_argument("--max-depth", type=int, default=4, help="Max tree depth.")
    p.add_argument("--learning-rate", type=float, default=0.05, help="Learning rate.")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    print(f"Loading training data from {args.data} ...")
    df = load_data(args.data)
    y = derive_target(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    default_rate = float(y.mean())
    print(f"Loaded {len(df)} rows; default rate = {default_rate:.4f} ({int(y.sum())} positive).")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )
    print(f"Stratified split: {len(X_train)} train / {len(X_val)} validation.")

    # Handle class imbalance the XGBoost way: weight the positive class by the
    # negative/positive ratio, computed on the TRAIN split only (no validation leakage).
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos else 1.0
    print(f"Imbalance: scale_pos_weight = {scale_pos_weight:.4f} (neg={n_neg}, pos={n_pos}).")

    hyperparameters = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "scale_pos_weight": scale_pos_weight,
        "random_state": args.seed,
    }
    pipeline = build_full_pipeline(**hyperparameters)

    print("Fitting pipeline on training split ...")
    pipeline.fit(X_train, y_train)

    val_proba = pipeline.predict_proba(X_val)[:, 1]
    metrics = compute_metrics(y_val, val_proba, threshold=0.5)
    print("\nValidation metrics:")
    print(format_metrics(metrics))

    metadata = ArtifactMetadata(
        trained_at=utc_now_iso(),
        n_training_rows=int(len(X_train)),
        default_rate=default_rate,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        hyperparameters=hyperparameters,
        sklearn_version=sklearn.__version__,
        model_class=type(pipeline.named_steps["model"]).__name__,
    )
    ModelArtifact(pipeline=pipeline, metadata=metadata).save(args.output)
    print(f"\nSaved artifact to {args.output} (trained_at={metadata.trained_at}).")


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        run(args)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary: report and exit non-zero
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
