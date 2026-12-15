"""Tests for classical ML models, PyTorch TabularMLP, and probability calibration."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from finguard.models import (
    CalibratedFinancialModel,
    HistGradientBoostingModel,
    LogisticRegressionModel,
    TabularMLPModel,
)


def test_logistic_regression_fits_and_predicts(sample_splits) -> None:
    model = LogisticRegressionModel(seed=42).fit(sample_splits.X_train, sample_splits.y_train)
    probs = model.predict_proba(sample_splits.X_test)
    assert probs.shape == (len(sample_splits.y_test),)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert roc_auc_score(sample_splits.y_test, probs) > 0.65

    importances = model.feature_importances(sample_splits.feature_names)
    assert abs(sum(importances.values()) - 1.0) < 0.02


def test_hist_gradient_boosting_and_platt_calibration(sample_splits) -> None:
    base = HistGradientBoostingModel(seed=42, max_iter=60).fit(
        sample_splits.X_train, sample_splits.y_train
    )
    cal = CalibratedFinancialModel(base, method="sigmoid").fit(
        sample_splits.X_train,
        sample_splits.y_train,
        X_val=sample_splits.X_val,
        y_val=sample_splits.y_val,
    )
    probs = cal.predict_proba(sample_splits.X_test)
    assert probs.shape == (len(sample_splits.y_test),)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert roc_auc_score(sample_splits.y_test, probs) > 0.65


def test_pytorch_tabular_mlp_and_temperature_calibration(sample_splits) -> None:
    mlp = TabularMLPModel(
        seed=42,
        hidden_dims=[32, 16],
        epochs=8,
        batch_size=64,
    ).fit(
        sample_splits.X_train,
        sample_splits.y_train,
        X_val=sample_splits.X_val,
        y_val=sample_splits.y_val,
    )
    cal = CalibratedFinancialModel(mlp, method="temperature").fit(
        sample_splits.X_train,
        sample_splits.y_train,
        X_val=sample_splits.X_val,
        y_val=sample_splits.y_val,
    )
    probs = cal.predict_proba(sample_splits.X_test)
    assert probs.shape == (len(sample_splits.y_test),)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert cal.temperature_ > 0.0
    assert roc_auc_score(sample_splits.y_test, probs) > 0.62

    local = cal.local_feature_contributions(sample_splits.X_test[0], sample_splits.feature_names)
    assert len(local) == len(sample_splits.feature_names)
