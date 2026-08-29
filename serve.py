"""
serve.py — HTTP serving layer (FastAPI).

    uvicorn serve:app --host 0.0.0.0 --port 8080
    MODEL_PATH=model.joblib uvicorn serve:app --host 0.0.0.0 --port 8080

Contract
--------
GET  /health        -> {"status": "ok"}                       (cheap, no model call)
POST /score         -> single applicant prediction
POST /score/batch   -> up to 500 applicants, predictions in the same order

The model artifact is loaded exactly once at startup (FastAPI lifespan) and reused for
every request — never per request. All feature transformation happens *inside* the loaded
artifact's pipeline; there is deliberately no bespoke preprocessing here, so training and
serving cannot drift.

Missing required feature fields -> HTTP 422 (pydantic validation). Any unexpected internal
error -> HTTP 500 with a generic message; stack traces go to logs, never the response body.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from artifact import ModelArtifact
from preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES

logger = logging.getLogger("payflex.serve")

MODEL_PATH = os.environ.get("MODEL_PATH", "model.joblib")
DECISION_THRESHOLD = float(os.environ.get("SCORE_THRESHOLD", "0.5"))
MAX_BATCH_SIZE = 500

# Holds the warm artifact for the lifetime of the process.
_state: dict = {"artifact": None}


# --------------------------------------------------------------------------------------
# Request / response schemas
# --------------------------------------------------------------------------------------
class Applicant(BaseModel):
    """A single scoring request.

    Every feature key is required (a missing key yields HTTP 422). Values may be null:
    the artifact's imputers fill them, exactly as during training. ``model_config`` forbids
    unknown fields so malformed payloads fail loudly rather than being silently ignored.
    """

    model_config = {"extra": "forbid"}

    account_age_days: Optional[float]
    num_transactions_30d: Optional[float]
    avg_transaction_value: Optional[float]
    num_missed_payments_12m: Optional[float]
    outstanding_balance: Optional[float]
    credit_utilization_ratio: Optional[float]
    num_active_products: Optional[float]
    region: Optional[str]
    employment_status: Optional[str]


class BatchRequest(BaseModel):
    applicants: List[Applicant] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class Prediction(BaseModel):
    default_probability: float
    predicted_default: int
    model_trained_at: str


class BatchPrediction(BaseModel):
    predictions: List[Prediction]
    model_trained_at: str


class Health(BaseModel):
    status: str


# --------------------------------------------------------------------------------------
# App + lifespan (warm model load)
# --------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading model artifact from %s ...", MODEL_PATH)
    _state["artifact"] = ModelArtifact.load(MODEL_PATH)
    logger.info(
        "Model warm (trained_at=%s).", _state["artifact"].metadata.trained_at
    )
    yield
    _state["artifact"] = None


app = FastAPI(title="PayFlex Scoring Service", version="1.0", lifespan=lifespan)


def _artifact() -> ModelArtifact:
    artifact = _state["artifact"]
    if artifact is None:  # pragma: no cover - defensive; lifespan should have run
        raise RuntimeError("Model artifact is not loaded.")
    return artifact


def _score_frame(applicants: List[Applicant]) -> List[dict]:
    """Run a batch of applicants through the warm pipeline, preserving input order."""
    artifact = _artifact()
    rows = [a.model_dump() for a in applicants]
    # Column order pinned to the training contract.
    X = pd.DataFrame(rows, columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    proba = artifact.pipeline.predict_proba(X)[:, 1]
    trained_at = artifact.metadata.trained_at
    return [
        {
            "default_probability": float(p),
            "predicted_default": int(p >= DECISION_THRESHOLD),
            "model_trained_at": trained_at,
        }
        for p in proba
    ]


# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------
@app.get("/health", response_model=Health)
def health() -> Health:
    # Intentionally does not touch the model — must return in well under 10 ms.
    return Health(status="ok")


@app.post("/score", response_model=Prediction)
def score(applicant: Applicant) -> Prediction:
    result = _score_frame([applicant])[0]
    return Prediction(**result)


@app.post("/score/batch", response_model=BatchPrediction)
def score_batch(request: BatchRequest) -> BatchPrediction:
    results = _score_frame(request.applicants)
    return BatchPrediction(
        predictions=[Prediction(**r) for r in results],
        model_trained_at=_artifact().metadata.trained_at,
    )


# --------------------------------------------------------------------------------------
# Error handling — never leak internals
# --------------------------------------------------------------------------------------
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error scoring request to %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error while scoring the request."},
    )
