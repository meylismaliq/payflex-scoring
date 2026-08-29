"""Tests for serve.py using FastAPI's TestClient: schema, status codes, and error handling."""

from __future__ import annotations


VALID_APPLICANT = {
    "account_age_days": 720.0,
    "num_transactions_30d": 14.0,
    "avg_transaction_value": 98.0,
    "num_missed_payments_12m": 0.0,
    "outstanding_balance": 1200.0,
    "credit_utilization_ratio": 0.25,
    "num_active_products": 2.0,
    "region": "North",
    "employment_status": "Full-time",
}

# Deterministic-default profile: 4 missed payments triggers the hard rule.
DEFAULTING_APPLICANT = {**VALID_APPLICANT, "num_missed_payments_12m": 4.0,
                        "credit_utilization_ratio": 0.9}


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_score_response_schema(client):
    resp = client.post("/score", json=VALID_APPLICANT)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"default_probability", "predicted_default", "model_trained_at"}
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["predicted_default"] in (0, 1)
    assert isinstance(body["model_trained_at"], str) and body["model_trained_at"]


def test_score_missing_feature_returns_422(client):
    payload = {k: v for k, v in VALID_APPLICANT.items() if k != "region"}
    resp = client.post("/score", json=payload)
    assert resp.status_code == 422
    # Error body should name the missing field.
    assert "region" in resp.text


def test_score_extra_field_rejected_422(client):
    payload = {**VALID_APPLICANT, "unexpected_field": 1}
    resp = client.post("/score", json=payload)
    assert resp.status_code == 422


def test_score_null_value_is_imputed_not_rejected(client):
    # A present-but-null feature is allowed (imputed by the pipeline), not a 422.
    payload = {**VALID_APPLICANT, "account_age_days": None}
    resp = client.post("/score", json=payload)
    assert resp.status_code == 200


def test_batch_preserves_order_and_size(client):
    applicants = [VALID_APPLICANT, DEFAULTING_APPLICANT, VALID_APPLICANT]
    resp = client.post("/score/batch", json={"applicants": applicants})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 3
    # The defaulting applicant (index 1) must score strictly higher than the clean ones.
    probs = [p["default_probability"] for p in body["predictions"]]
    assert probs[1] > probs[0]
    assert probs[1] > probs[2]


def test_batch_over_limit_returns_422(client):
    applicants = [VALID_APPLICANT] * 501
    resp = client.post("/score/batch", json={"applicants": applicants})
    assert resp.status_code == 422


def test_batch_empty_returns_422(client):
    resp = client.post("/score/batch", json={"applicants": []})
    assert resp.status_code == 422


def test_internal_error_returns_500_without_leaking_details(model_path, monkeypatch):
    """An unexpected error during scoring must yield HTTP 500 with a generic message —
    no exception text or stack trace in the response body."""
    import importlib

    from fastapi.testclient import TestClient

    import serve as serve_module

    importlib.reload(serve_module)

    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    # Force an unexpected error inside the scoring path.
    monkeypatch.setattr(serve_module, "_score_frame", boom)

    # raise_server_exceptions=False so the client returns the handler's response
    # instead of re-raising the exception into the test.
    with TestClient(serve_module.app, raise_server_exceptions=False) as c:
        resp = c.post("/score", json=VALID_APPLICANT)

    assert resp.status_code == 500
    assert resp.json()["detail"] == "Internal server error while scoring the request."
    # The internal exception message and any traceback must NOT leak.
    assert "secret internal detail" not in resp.text
    assert "Traceback" not in resp.text
