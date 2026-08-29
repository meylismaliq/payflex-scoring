"""
preprocess.py — the shared contract between offline experimentation and online serving.

Data scientists import this module directly in notebooks; train.py and serve.py use the
*same* code paths. There must be exactly one definition of "what a feature is" and "how it
is transformed" in the whole system, and it lives here.

Public API
----------
NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES : canonical input columns
REGION_CATEGORIES, EMPLOYMENT_CATEGORIES             : fixed category vocabularies
TARGET                                               : derived label column name
load_data(path)        : read a CSV and validate its schema
derive_target(df)      : deterministic label derivation (no side effects)
build_preprocessor()   : the ColumnTransformer, inspectable on its own
build_full_pipeline()  : preprocessor + estimator, ready to .fit()/.predict()
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# --------------------------------------------------------------------------------------
# Canonical feature contract
# --------------------------------------------------------------------------------------
NUMERIC_FEATURES: List[str] = [
    "account_age_days",
    "num_transactions_30d",
    "avg_transaction_value",
    "num_missed_payments_12m",
    "outstanding_balance",
    "credit_utilization_ratio",
    "num_active_products",
]

CATEGORICAL_FEATURES: List[str] = [
    "region",
    "employment_status",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Fixed category vocabularies. Pinning these guarantees that one-hot encoding produces the
# *same feature columns in the same order* whether we see all four regions in a batch or
# only one. Without this, a single-applicant request could produce a different feature
# space than training and silently corrupt predictions.
REGION_CATEGORIES: List[str] = ["North", "South", "East", "West"]
EMPLOYMENT_CATEGORIES: List[str] = ["Full-time", "Part-time", "Self-employed", "Unemployed"]

TARGET: str = "default"

# Label-derivation thresholds (kept as named constants so the rule is auditable).
_MISSED_PAYMENTS_HARD = 3       # default if missed payments >= 3
_MISSED_PAYMENTS_SOFT = 2       # OR missed payments >= 2 ...
_UTILIZATION_THRESHOLD = 0.70   # ... AND utilization >= 0.70


class SchemaError(ValueError):
    """Raised when an input frame is missing required feature columns."""


# --------------------------------------------------------------------------------------
# Data loading + label derivation
# --------------------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load a CSV of applicants and validate that all expected feature columns are present.

    Raises
    ------
    SchemaError
        If any column in ALL_FEATURES is missing, with a clear message listing them.
    """
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Validate that ``df`` contains every required feature column."""
    missing = [c for c in ALL_FEATURES if c not in df.columns]
    if missing:
        raise SchemaError(
            "Input is missing required feature column(s): "
            f"{missing}. Expected all of: {ALL_FEATURES}."
        )


def derive_target(df: pd.DataFrame) -> pd.Series:
    """Derive the binary default label from repayment behaviour.

        default = 1 if num_missed_payments_12m >= 3
                    OR (num_missed_payments_12m >= 2 AND credit_utilization_ratio >= 0.70)

    Deterministic and side-effect free: it does not mutate ``df``. Returns an int Series
    (0/1) aligned to ``df.index``.
    """
    missed = df["num_missed_payments_12m"]
    utilization = df["credit_utilization_ratio"]

    label = (missed >= _MISSED_PAYMENTS_HARD) | (
        (missed >= _MISSED_PAYMENTS_SOFT) & (utilization >= _UTILIZATION_THRESHOLD)
    )
    return label.astype(int).rename(TARGET)


# --------------------------------------------------------------------------------------
# Preprocessing pipeline
# --------------------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Build the feature-transformation step, independent of any model.

    Numeric features   : median imputation (robust to outliers/skew in financial data),
                         then standard scaling so the same preprocessor is safe for
                         scale-sensitive models (logistic regression, SVM) that modelers
                         may swap in — tree models are scale-invariant, so this is lossless
                         for the default estimator.
    Categorical features: most-frequent imputation, then one-hot encoding with *fixed*
                         category vocabularies and handle_unknown="ignore" so an unseen or
                         malformed category degrades gracefully to an all-zero group
                         instead of raising at inference time.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[REGION_CATEGORIES, EMPLOYMENT_CATEGORIES],
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def default_model(**kwargs) -> BaseEstimator:
    """The default estimator: an XGBoost gradient-boosted tree classifier.

    Chosen for strong tabular performance, fast (sub-millisecond) single-row inference, and
    robust regularisation. Class imbalance (~10% positive) is handled via
    ``scale_pos_weight`` — XGBoost has no ``class_weight``. It defaults to 1.0 here (no
    reweighting) because the correct value depends on the training label balance; train.py
    computes ``scale_pos_weight = n_negative / n_positive`` from the training split and
    passes it through. Any kwargs override the defaults.
    """
    params = dict(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        scale_pos_weight=1.0,
        random_state=42,
        n_jobs=0,  # 0 -> use all available cores at fit; single-row inference stays fast
    )
    params.update(kwargs)
    return XGBClassifier(**params)


def build_full_pipeline(model: Optional[BaseEstimator] = None, **model_kwargs) -> Pipeline:
    """Assemble preprocessing + estimator into one fittable pipeline.

    Examples
    --------
    Default model:
        pipe = build_full_pipeline()

    Swap the estimator without touching preprocessing (the whole point of the contract):
        from sklearn.linear_model import LogisticRegression
        pipe = build_full_pipeline(model=LogisticRegression(max_iter=1000))

    Vary default-model hyperparameters:
        pipe = build_full_pipeline(learning_rate=0.1, max_depth=6)
    """
    if model is None:
        model = default_model(**model_kwargs)
    elif model_kwargs:
        raise ValueError(
            "Pass hyperparameters either via an explicit `model=` instance or as kwargs "
            "for the default model, not both."
        )

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )
