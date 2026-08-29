"""
metrics.py — model-agnostic evaluation metrics.

Kept separate from both preprocessing and any specific model so that adding a new metric
means editing one small, independently testable function. train.py and evaluate.py both
call ``compute_metrics`` so "validation metrics" and "evaluation metrics" are guaranteed
to be computed identically.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> Dict:
    """Compute the standard classification metrics for a binary default model.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Ground-truth labels.
    y_proba : array-like of float in [0, 1]
        Predicted probability of the positive (default) class.
    threshold : float
        Decision threshold applied to ``y_proba`` for the label-based metrics.

    Returns
    -------
    dict with keys: auc_roc, auc_pr, f1, precision, recall, threshold,
    confusion_matrix ({tn, fp, fn, tp}), n_samples, n_positives.

    Threshold-free metrics (AUC-ROC, AUC-PR) are undefined when only one class is present;
    they are reported as ``None`` in that case rather than raising, so a degenerate batch
    still produces a report.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)

    both_classes_present = len(np.unique(y_true)) == 2

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "auc_roc": float(roc_auc_score(y_true, y_proba)) if both_classes_present else None,
        "auc_pr": (
            float(average_precision_score(y_true, y_proba))
            if both_classes_present
            else None
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "n_samples": int(y_true.shape[0]),
        "n_positives": int(y_true.sum()),
    }


def format_metrics(metrics: Dict) -> str:
    """Human-readable one-block summary for stdout."""
    cm = metrics["confusion_matrix"]

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    lines = [
        f"  AUC-ROC   : {fmt(metrics['auc_roc'])}",
        f"  AUC-PR    : {fmt(metrics['auc_pr'])}",
        f"  F1        : {fmt(metrics['f1'])}",
        f"  Precision : {fmt(metrics['precision'])}",
        f"  Recall    : {fmt(metrics['recall'])}",
        f"  Threshold : {fmt(metrics['threshold'])}",
        f"  Confusion : TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}",
        f"  Samples   : {metrics['n_samples']} (positives={metrics['n_positives']})",
    ]
    return "\n".join(lines)
