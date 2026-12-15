"""Subgroup and cohort error analysis for financial risk models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score


class SliceMetric(BaseModel):
    """Performance diagnostics for a single data cohort slice."""

    slice_column: str
    slice_value: str
    count: int
    true_default_rate: float
    predicted_flag_rate: float
    avg_predicted_prob: float
    roc_auc: float | None
    brier_score: float
    f1: float


def evaluate_slices(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_columns: list[str],
    threshold: float = 0.35,
    min_slice_size: int = 15,
) -> list[SliceMetric]:
    """Compute per-cohort discrimination and calibration diagnostics to uncover failure modes."""
    y_t = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    y_pred = (probs >= threshold).astype(np.int64)

    results: list[SliceMetric] = []
    for col in slice_columns:
        if col not in df.columns:
            continue
        for value in sorted(df[col].astype(str).unique()):
            mask = (df[col].astype(str) == value).to_numpy()
            count = int(mask.sum())
            if count < min_slice_size:
                continue

            sub_y = y_t[mask]
            sub_p = probs[mask]
            sub_pred = y_pred[mask]
            auc = (
                round(float(roc_auc_score(sub_y, sub_p)), 4)
                if len(np.unique(sub_y)) >= 2
                else None
            )
            results.append(
                SliceMetric(
                    slice_column=col,
                    slice_value=value,
                    count=count,
                    true_default_rate=round(float(sub_y.mean()), 4),
                    predicted_flag_rate=round(float(sub_pred.mean()), 4),
                    avg_predicted_prob=round(float(sub_p.mean()), 4),
                    roc_auc=auc,
                    brier_score=round(float(brier_score_loss(sub_y, sub_p)), 4),
                    f1=round(float(f1_score(sub_y, sub_pred, zero_division=0)), 4),
                )
            )
    return results
