# Decision Log

## Decision: Bundle preprocessor + model in a single versioned artifact
Chose: One joblib file containing `{pipeline, metadata}`, where `pipeline` is the fitted
`Pipeline([preprocess, model])` and metadata records training timestamp, row count, default rate,
feature names, hyperparameters, and library versions.
Alternatives considered: Saving the model and preprocessor as separate files; saving raw model
weights plus a config describing preprocessing.
Reasoning: Pairing a model with the wrong preprocessor version is one of the most common production
ML failures. A single artifact makes that mismatch structurally impossible and gives serving a
single thing to load and warm.
Risk: joblib artifacts are Python/sklearn-version sensitive; loading under a very different sklearn
can break. Mitigated by pinning versions in `requirements.txt` and recording `sklearn_version` in
metadata for validation.

## Decision: XGBoost (XGBClassifier) with scale_pos_weight as the default model
Chose: XGBoost gradient-boosted trees, with `scale_pos_weight = n_negative / n_positive`
computed on the training split to handle the ~10% positive rate.
Alternatives considered: scikit-learn `HistGradientBoostingClassifier` (no extra dependency,
native `class_weight`); logistic regression (simpler, linear); random forest;
SMOTE/resampling for imbalance.
Reasoning: XGBoost gives strong out-of-the-box tabular performance with fast sub-millisecond
single-row inference (well inside the 200 ms p99 SLA), mature regularisation, and
`scale_pos_weight` for imbalance without injecting synthetic rows. The shared preprocessor
keeps scaling/encoding so a modeler can still swap to any sklearn-compatible estimator with
`build_full_pipeline(model=…)`.
Risk: XGBoost adds a dependency whose native library needs the OpenMP runtime (`libgomp1`),
so the serving image installs it explicitly; and boosted trees are less interpretable than a
linear model for a credit decision. The model seam lets the risk team substitute an
interpretable model if regulatory explainability is required.

## Decision: Fixed one-hot category vocabularies + handle_unknown="ignore"
Chose: Hard-code the four regions and four employment statuses as encoder categories.
Alternatives considered: Learning categories from the training frame at fit time (sklearn default).
Reasoning: Guarantees an identical feature space at training and inference regardless of which
categories appear in a given request or batch. A single-applicant call with one region still emits
all four region columns; an unknown category becomes an all-zero group instead of a 500.
Risk: A genuinely new, legitimate category (e.g. a new region) is silently ignored until the
vocabulary is updated and the model retrained. Acceptable because it fails safe (no crash) and new
categories are a deliberate, reviewable change.

## Decision: Warm-load the model once via FastAPI lifespan; no preprocessing in serve.py
Chose: Load the artifact in the app's `lifespan` startup into process state; every route reuses it;
serve.py contains zero transformation logic.
Alternatives considered: Lazy-load on first request; reload per request; a bespoke feature-prep
function in the serving layer.
Reasoning: Meets "warm before first request" and keeps p99 latency stable (no cold-start on request
paths). Keeping all transformation inside the artifact eliminates any chance of train/serve skew.
Risk: A single warm process per container means one worker per task; throughput scales horizontally
via container replicas rather than in-process workers. This matches the Fargate + ALB autoscaling
design.

## Decision: Required-but-nullable request fields (extra="forbid")
Chose: In the pydantic `Applicant` schema, every feature key is required (missing key → 422) but its
value may be null (null → imputed by the pipeline); unknown fields are rejected.
Alternatives considered: Optional fields with defaults (missing key silently treated as null);
allowing arbitrary extra fields.
Reasoning: Distinguishes a malformed contract (a caller that forgot a feature — a bug worth a 422)
from a legitimately-missing value (imputed, as in training). `extra="forbid"` catches typos in
field names instead of silently dropping them.
Risk: Stricter than some clients may expect; a caller sending an extra diagnostic field gets a 422.
Documented in the API contract; the strictness is intentional to protect scoring integrity.
