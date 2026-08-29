"""Shared pytest fixtures: synthetic data and a trained model artifact for serving tests."""

from __future__ import annotations

import importlib
import os

import numpy as np
import pandas as pd
import pytest

from artifact import ArtifactMetadata, ModelArtifact, utc_now_iso
from preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_full_pipeline,
    derive_target,
)


def make_applicants(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic applicant frame that contains both default classes."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "account_age_days": rng.integers(30, 2000, n).astype(float),
            "num_transactions_30d": rng.integers(0, 40, n).astype(float),
            "avg_transaction_value": rng.uniform(10, 300, n),
            # Spread missed payments across 0..4 so the >=2 / >=3 rules both fire.
            "num_missed_payments_12m": rng.integers(0, 5, n).astype(float),
            "outstanding_balance": rng.uniform(0, 3000, n),
            "credit_utilization_ratio": rng.uniform(0.0, 1.0, n),
            "num_active_products": rng.integers(1, 5, n).astype(float),
            "region": rng.choice(["North", "South", "East", "West"], n),
            "employment_status": rng.choice(
                ["Full-time", "Part-time", "Self-employed", "Unemployed"], n
            ),
        }
    )
    return df


@pytest.fixture(scope="session")
def training_frame() -> pd.DataFrame:
    return make_applicants(n=300, seed=42)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, training_frame) -> str:
    """Train a small artifact once per session and expose it via MODEL_PATH."""
    df = training_frame
    y = derive_target(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    pipeline = build_full_pipeline()
    pipeline.fit(X, y)

    artifact = ModelArtifact(
        pipeline=pipeline,
        metadata=ArtifactMetadata(
            trained_at=utc_now_iso(),
            n_training_rows=len(X),
            default_rate=float(y.mean()),
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            hyperparameters={},
            model_class=type(pipeline.named_steps["model"]).__name__,
        ),
    )
    path = tmp_path_factory.mktemp("artifact") / "model.joblib"
    artifact.save(str(path))
    os.environ["MODEL_PATH"] = str(path)
    return str(path)


@pytest.fixture
def client(model_path):
    """A FastAPI TestClient with the artifact warm-loaded via lifespan."""
    from fastapi.testclient import TestClient

    import serve as serve_module

    importlib.reload(serve_module)  # re-read MODEL_PATH from the environment
    with TestClient(serve_module.app) as test_client:
        yield test_client
