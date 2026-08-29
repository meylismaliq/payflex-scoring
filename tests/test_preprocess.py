"""Tests for preprocess.py: label derivation, schema validation, and the transformer.

These assert specific computed values and exercise edge cases (missing values,
zero-variance feature, single row) independently of any model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import preprocess as pp
from preprocess import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SchemaError,
    build_preprocessor,
    derive_target,
    validate_schema,
)


def _row(**overrides):
    base = {
        "account_age_days": 700.0,
        "num_transactions_30d": 12.0,
        "avg_transaction_value": 90.0,
        "num_missed_payments_12m": 0.0,
        "outstanding_balance": 1000.0,
        "credit_utilization_ratio": 0.3,
        "num_active_products": 2.0,
        "region": "North",
        "employment_status": "Full-time",
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------------------
# derive_target — exact truth-table assertions on the labelling rule
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "missed, util, expected",
    [
        (3.0, 0.10, 1),   # hard rule: >=3 regardless of utilization
        (4.0, 0.00, 1),   # hard rule
        (2.0, 0.70, 1),   # soft rule: exactly at both thresholds
        (2.0, 0.71, 1),   # soft rule above utilization threshold
        (2.0, 0.69, 0),   # soft rule: utilization just below threshold
        (1.0, 0.99, 0),   # missed payments below soft threshold
        (0.0, 1.00, 0),   # no missed payments
    ],
)
def test_derive_target_truth_table(missed, util, expected):
    df = pd.DataFrame([_row(num_missed_payments_12m=missed, credit_utilization_ratio=util)])
    assert int(derive_target(df).iloc[0]) == expected


def test_derive_target_is_side_effect_free():
    df = pd.DataFrame([_row(num_missed_payments_12m=3.0)])
    before = df.copy(deep=True)
    _ = derive_target(df)
    pd.testing.assert_frame_equal(df, before)  # input untouched
    assert pp.TARGET not in df.columns


def test_derive_target_dtype_and_name():
    df = pd.DataFrame([_row(), _row(num_missed_payments_12m=3.0)])
    y = derive_target(df)
    assert y.name == "default"
    assert y.tolist() == [0, 1]


# --------------------------------------------------------------------------------------
# Schema validation
# --------------------------------------------------------------------------------------
def test_validate_schema_raises_with_missing_columns_named():
    df = pd.DataFrame([_row()]).drop(columns=["region", "outstanding_balance"])
    with pytest.raises(SchemaError) as exc:
        validate_schema(df)
    msg = str(exc.value)
    assert "region" in msg and "outstanding_balance" in msg


def test_validate_schema_passes_on_full_frame():
    validate_schema(pd.DataFrame([_row()]))  # should not raise


# --------------------------------------------------------------------------------------
# build_preprocessor — output shape, one-hot values, imputation, edge cases
# --------------------------------------------------------------------------------------
EXPECTED_N_COLUMNS = len(NUMERIC_FEATURES) + 4 + 4  # 7 numeric + 4 region + 4 employment


def test_preprocessor_output_shape_and_onehot_values():
    df = pd.DataFrame([_row() for _ in range(10)])
    pre = build_preprocessor()
    out = pre.fit_transform(df)
    assert out.shape == (10, EXPECTED_N_COLUMNS)

    # Categorical block starts after the 7 numeric columns. All rows are North/Full-time,
    # so region one-hot == [1,0,0,0] and employment one-hot == [1,0,0,0].
    cat_block = out[0, len(NUMERIC_FEATURES):]
    np.testing.assert_array_equal(cat_block, np.array([1, 0, 0, 0, 1, 0, 0, 0]))


def test_preprocessor_imputes_missing_values_no_nan_out():
    # Missing numeric (account_age_days) and missing categorical (employment_status).
    rows = [_row() for _ in range(5)]
    rows[0]["account_age_days"] = np.nan
    rows[1]["employment_status"] = None
    df = pd.DataFrame(rows)
    out = build_preprocessor().fit_transform(df)
    assert not np.isnan(out).any()


def test_preprocessor_zero_variance_feature_becomes_zeros():
    # outstanding_balance is constant -> zero variance. StandardScaler must not produce NaN;
    # a mean-centred constant column collapses to all zeros.
    df = pd.DataFrame([_row(outstanding_balance=500.0) for _ in range(8)])
    out = build_preprocessor().fit_transform(df)
    col = NUMERIC_FEATURES.index("outstanding_balance")
    np.testing.assert_allclose(out[:, col], 0.0, atol=1e-12)
    assert not np.isnan(out).any()


def test_preprocessor_unknown_category_degrades_to_all_zero():
    train = pd.DataFrame([_row() for _ in range(5)])
    pre = build_preprocessor().fit(train)
    # An unseen region should map to an all-zero region one-hot (handle_unknown="ignore").
    unknown = pd.DataFrame([_row(region="Mars")])
    out = pre.transform(unknown)
    region_block = out[0, len(NUMERIC_FEATURES):len(NUMERIC_FEATURES) + 4]
    np.testing.assert_array_equal(region_block, np.zeros(4))


def test_preprocessor_single_row_transform():
    train = pd.DataFrame([_row() for _ in range(6)])
    pre = build_preprocessor().fit(train)
    out = pre.transform(pd.DataFrame([_row()]))
    assert out.shape == (1, EXPECTED_N_COLUMNS)
    assert not np.isnan(out).any()


# --------------------------------------------------------------------------------------
# Default model contract
# --------------------------------------------------------------------------------------
def test_default_model_is_xgboost():
    from xgboost import XGBClassifier

    from preprocess import build_full_pipeline

    pipe = build_full_pipeline()
    model = pipe.named_steps["model"]
    assert isinstance(model, XGBClassifier)


def test_default_model_kwargs_override():
    from preprocess import build_full_pipeline

    pipe = build_full_pipeline(n_estimators=123, scale_pos_weight=4.0)
    model = pipe.named_steps["model"]
    assert model.get_params()["n_estimators"] == 123
    assert model.get_params()["scale_pos_weight"] == 4.0
