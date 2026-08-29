# PayFlex Scoring — Design

## Preprocessing: numeric vs. categorical
All transformation lives in one place — `preprocess.py::build_preprocessor()`, a scikit-learn
`ColumnTransformer`:
- **Numeric (7 features):** median imputation, then standard scaling. Median because the financial
  features are right-skewed and contain nulls; scaling is lossless for the default trees but keeps
  the shared preprocessor safe for scale-sensitive models a modeler might swap in.
- **Categorical (2 features):** most-frequent imputation, then one-hot encoding with **fixed
  category vocabularies** and `handle_unknown="ignore"`. Pinning categories guarantees the same
  output columns whether a request has one region or all four; an unknown category degrades to an
  all-zero group instead of raising.

## Class imbalance
The default rate is ~10.3%. The default model is **XGBoost** (`XGBClassifier`); imbalance is handled
with `scale_pos_weight = n_negative / n_positive` (~8.7), computed in `train.py` from the **training
split only** and stored in the artifact metadata. This avoids resampling and keeps training
deterministic. Reporting emphasises **AUC-PR, precision, and recall** alongside AUC-ROC, since
AUC-ROC is optimistic under imbalance.

## Identical preprocessing at train and inference time
The fitted preprocessor and model are bundled in **one artifact** (`ModelArtifact`, a joblib bundle
of `{pipeline, metadata}`). Training fits `Pipeline([preprocess, model])`; serving calls
`predict_proba` on that same fitted pipeline, so the training medians, scaler stats, and one-hot
vocabularies are replayed identically. There is **no transformation logic in `serve.py`**. If
preprocessing drifted (different imputation value or column order) the model would silently receive
mis-encoded features and return confidently wrong scores with no error — the classic train/serve
skew. Bundling makes that impossible: the model cannot be loaded without its exact preprocessor.

## Deployment architecture (AWS)
- **Compute:** container on **ECS Fargate** behind an **Application Load Balancer**. The image is
  self-contained (model baked in, warm-loaded once at startup), so a task serves within seconds.
- **Auto-scaling:** ECS target-tracking on ALB `RequestCountPerTarget` (CPU as backstop); min 2
  tasks across 2 AZs for the 99.9% availability target.
- **SLA instrumentation:** ALB CloudWatch metrics — `TargetResponseTime` **p99** (the 200 ms / 2 s
  latency SLAs), `HTTPCode_Target_5XX_Count` (error rate), `HealthyHostCount` (availability); alarm
  on p99 latency and 5xx rate. Track AUC-PR/recall drift offline via `evaluate.py` on labelled
  cohorts. Artifacts versioned in **S3**, promoted by tag; rollback = redeploy a prior artifact.

## Known limitation
The label is a **deterministic function of two input features** (`num_missed_payments_12m`,
`credit_utilization_ratio`), both fed to the model — so it trivially recovers the rule and scores a
perfect AUC of 1.0. This is **target leakage**, not real predictive skill: in production the label
must come from *observed future* repayment outcomes, and the rule-driving features should be
reconsidered. The pipeline is built to generalise — swap in a leakage-free label and different
features via `build_full_pipeline(model=…)` and nothing else changes.
