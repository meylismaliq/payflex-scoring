# PayFlex scoring service — production serving image.
# Multi-stage: build wheels with dev toolchain, then copy only runtime deps into a slim image.

# ---- Stage 1: build dependency wheels -------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build
COPY requirements.txt .
# Pre-build wheels so the final image needs no compiler toolchain.
RUN pip install --no-cache-dir --upgrade pip \
    && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

# ---- Stage 2: runtime -----------------------------------------------------------------
FROM python:3.11-slim AS runtime

# XGBoost's native library requires the OpenMP runtime at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for the service.
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# Install ONLY production dependencies (requirements.txt, not requirements-dev.txt).
COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Application code needed to serve. (train/evaluate/predict are not required at runtime,
# but preprocess/metrics/artifact are imported by serve.py.)
COPY preprocess.py metrics.py artifact.py serve.py ./

# Bake the model into the image by default. To inject a different model at runtime instead,
# mount it and override MODEL_PATH, e.g.:
#   docker run -p 8080:8080 -v $(pwd)/model.joblib:/models/model.joblib \
#              -e MODEL_PATH=/models/model.joblib <image>
COPY model.joblib ./model.joblib
ENV MODEL_PATH=/app/model.joblib

USER appuser

EXPOSE 8080

# Single worker keeps the model warm in one process; scale out via container replicas.
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
