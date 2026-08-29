# PayFlex Scoring Service

Training pipeline + HTTP serving layer for Meridian Financial's PayFlex default-risk model.

## Layout

| File | Purpose |
|------|---------|
| `preprocess.py` | Shared modeler contract: feature constants, `load_data`, `derive_target`, `build_preprocessor`, `build_full_pipeline`. Imported by both training and serving. |
| `metrics.py` | Model-agnostic metric computation (`compute_metrics`, `format_metrics`). |
| `artifact.py` | Versioned artifact: bundles fitted pipeline + metadata (`ModelArtifact`). |
| `train.py` / `evaluate.py` / `predict.py` | CLIs. |
| `serve.py` | FastAPI serving layer (`/health`, `/score`, `/score/batch`). |
| `Dockerfile` | Production serving image. |
| `tests/` | pytest suite. |
| `design.md`, `decision_log.md` | Design rationale and decisions. |

## Setup (virtual environment)

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Windows (bash):       source .venv/Scripts/activate
# Linux/macOS:          source .venv/bin/activate
pip install -r requirements-dev.txt   # prod deps + pytest/httpx
```

## Train, evaluate, predict

```bash
python train.py --data reference_data.csv --output model.joblib
python evaluate.py --model model.joblib --data current_data.csv --output eval_report.json
python predict.py --model model.joblib --data current_data.csv --output predictions.csv
```

## Serve

```bash
MODEL_PATH=model.joblib uvicorn serve:app --host 0.0.0.0 --port 8080

curl localhost:8080/health
curl -X POST localhost:8080/score -H 'content-type: application/json' \
  -d '{"account_age_days":720,"num_transactions_30d":14,"avg_transaction_value":98,
       "num_missed_payments_12m":0,"outstanding_balance":1200,"credit_utilization_ratio":0.25,
       "num_active_products":2,"region":"North","employment_status":"Full-time"}'
```

`/score/batch` accepts `{"applicants": [ ... up to 500 ... ]}` and returns predictions in order.

## Test

```bash
pytest
```

## Docker

```bash
docker build -t payflex-scoring .
docker run -p 8080:8080 payflex-scoring
# inject a different model at runtime instead of the baked-in one:
docker run -p 8080:8080 -v "$(pwd)/model.joblib:/models/model.joblib" \
  -e MODEL_PATH=/models/model.joblib payflex-scoring
```

Deployment architecture and SLA instrumentation: see `design.md`.

## Notebook usage (shared contract)

```python
from preprocess import load_data, derive_target, build_full_pipeline
from sklearn.linear_model import LogisticRegression

df = load_data("reference_data.csv")
y = derive_target(df)
pipe = build_full_pipeline(model=LogisticRegression(max_iter=1000))  # swap models freely
pipe.fit(df, y)
```
