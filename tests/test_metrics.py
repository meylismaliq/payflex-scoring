"""Tests for metrics.py: exact metric values, threshold behaviour, and degenerate inputs."""

from __future__ import annotations

import math

import pytest

from metrics import compute_metrics


def test_compute_metrics_known_values():
    # y_true=[0,0,1,1], y_proba=[0.1,0.4,0.35,0.8]
    # AUC-ROC: 3 of 4 positive/negative pairs correctly ordered -> 0.75.
    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.4, 0.35, 0.8]
    m = compute_metrics(y_true, y_proba, threshold=0.5)

    assert m["auc_roc"] == pytest.approx(0.75)
    # At threshold 0.5, y_pred=[0,0,0,1]: tp=1, fp=0, fn=1, tn=2.
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 * 1.0 * 0.5 / (1.0 + 0.5))
    assert m["n_samples"] == 4
    assert m["n_positives"] == 2


def test_threshold_changes_predictions():
    y_true = [0, 1, 1]
    y_proba = [0.2, 0.45, 0.6]
    low = compute_metrics(y_true, y_proba, threshold=0.3)   # preds [0,1,1] -> recall 1.0
    high = compute_metrics(y_true, y_proba, threshold=0.5)  # preds [0,0,1] -> recall 0.5
    assert low["recall"] == pytest.approx(1.0)
    assert high["recall"] == pytest.approx(0.5)


def test_perfect_separation_scores_one():
    y_true = [0, 0, 1, 1]
    y_proba = [0.01, 0.02, 0.98, 0.99]
    m = compute_metrics(y_true, y_proba, threshold=0.5)
    assert m["auc_roc"] == pytest.approx(1.0)
    assert m["auc_pr"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)


def test_all_same_label_returns_none_for_auc():
    # Edge case: only one class present -> AUC-ROC / AUC-PR undefined, reported as None,
    # but label-based metrics still compute without raising.
    y_true = [0, 0, 0, 0]
    y_proba = [0.1, 0.2, 0.3, 0.9]
    m = compute_metrics(y_true, y_proba, threshold=0.5)
    assert m["auc_roc"] is None
    assert m["auc_pr"] is None
    assert m["confusion_matrix"] == {"tn": 3, "fp": 1, "fn": 0, "tp": 0}
    assert m["recall"] == 0.0  # zero_division guard: no positives


def test_confusion_matrix_is_2x2_even_with_single_predicted_class():
    # All predicted negative; matrix must still expand to labels [0, 1].
    y_true = [0, 1]
    y_proba = [0.1, 0.2]
    m = compute_metrics(y_true, y_proba, threshold=0.9)
    cm = m["confusion_matrix"]
    assert set(cm.keys()) == {"tn", "fp", "fn", "tp"}
    assert cm == {"tn": 1, "fp": 0, "fn": 1, "tp": 0}
