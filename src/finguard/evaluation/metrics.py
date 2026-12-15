"""Financial classification and probability calibration metrics (ROC-AUC, PR-AUC, KS, Brier, ECE)."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class CalibrationBin(BaseModel):
    """Single bin of a reliability diagram."""

    bin_lower: float
    bin_upper: float
    count: int
    avg_confidence: float
    empirical_rate: float
    abs_gap: float


class ClassificationMetrics(BaseModel):
    """Complete quantitative evaluation bundle for a credit-risk model."""

    roc_auc: float
    pr_auc: float
    ks_statistic: float
    brier_score: float
    log_loss: float
    ece: float
    f1: float
    precision: float
    recall: float
    positive_rate_pred: float
    positive_rate_true: float
    calibration_bins: list[CalibrationBin]


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) separation statistic standard in credit risk."""
    y_t = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(y_t)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_t, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    total = max(len(y_t), 1)
    ece = 0.0
    bins: list[CalibrationBin] = []

    for i in range(n_bins):
        lower = float(edges[i])
        upper = float(edges[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)

        count = int(mask.sum())
        if count == 0:
            continue

        avg_conf = float(probs[mask].mean())
        emp_rate = float(y_t[mask].mean())
        gap = abs(avg_conf - emp_rate)
        ece += (count / total) * gap
        bins.append(
            CalibrationBin(
                bin_lower=round(lower, 3),
                bin_upper=round(upper, 3),
                count=count,
                avg_confidence=round(avg_conf, 4),
                empirical_rate=round(emp_rate, 4),
                abs_gap=round(gap, 4),
            )
        )

    return float(ece), bins


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.35,
    n_bins: int = 10,
) -> ClassificationMetrics:
    """Compute discrimination, calibration, and thresholded decision metrics."""
    y_t = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_pred = (probs >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_t)) >= 2
    roc_auc = float(roc_auc_score(y_t, probs)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_t, probs)) if has_both_classes else float(y_t.mean())
    ks = ks_statistic(y_t, probs)
    brier = float(brier_score_loss(y_t, probs))
    nll = float(log_loss(y_t, probs, labels=[0, 1]))
    ece, cal_bins = expected_calibration_error(y_t, probs, n_bins=n_bins)

    return ClassificationMetrics(
        roc_auc=round(roc_auc, 4),
        pr_auc=round(pr_auc, 4),
        ks_statistic=round(ks, 4),
        brier_score=round(brier, 4),
        log_loss=round(nll, 4),
        ece=round(ece, 4),
        f1=round(float(f1_score(y_t, y_pred, zero_division=0)), 4),
        precision=round(float(precision_score(y_t, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_t, y_pred, zero_division=0)), 4),
        positive_rate_pred=round(float(y_pred.mean()), 4),
        positive_rate_true=round(float(y_t.mean()), 4),
        calibration_bins=cal_bins,
    )
