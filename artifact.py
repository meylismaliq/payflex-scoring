"""
artifact.py — versioned model artifact save/load.

The artifact bundles the *fitted* pipeline (preprocessor + model together) with metadata.
Bundling avoids the single most common production failure mode: pairing a model with a
preprocessor it was not trained against. There is one file, one version, one contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List

import joblib
from sklearn.pipeline import Pipeline

ARTIFACT_SCHEMA_VERSION = "1.0"


@dataclass
class ArtifactMetadata:
    """Metadata travelling with every saved model."""

    trained_at: str
    n_training_rows: int
    default_rate: float
    numeric_features: List[str]
    categorical_features: List[str]
    hyperparameters: Dict
    schema_version: str = ARTIFACT_SCHEMA_VERSION
    sklearn_version: str = ""
    model_class: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ModelArtifact:
    """A fitted pipeline plus its metadata — the unit that gets saved and served."""

    pipeline: Pipeline
    metadata: ArtifactMetadata

    def save(self, path: str) -> None:
        joblib.dump(
            {"pipeline": self.pipeline, "metadata": self.metadata.to_dict()},
            path,
        )

    @classmethod
    def load(cls, path: str) -> "ModelArtifact":
        blob = joblib.load(path)
        if not isinstance(blob, dict) or "pipeline" not in blob or "metadata" not in blob:
            raise ValueError(
                f"{path} is not a valid model artifact "
                "(expected keys 'pipeline' and 'metadata')."
            )
        return cls(
            pipeline=blob["pipeline"],
            metadata=ArtifactMetadata(**blob["metadata"]),
        )


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string (used for the training timestamp)."""
    return datetime.now(timezone.utc).isoformat()
