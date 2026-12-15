"""Unified classical ML, PyTorch deep learning, and post-hoc probability calibration models."""

from __future__ import annotations

from finguard.config import ModelSpec
from finguard.models.base import BaseFinancialModel
from finguard.models.calibration import CalibratedFinancialModel
from finguard.models.classical import HistGradientBoostingModel, LogisticRegressionModel
from finguard.models.neural import TabularMLPModel


def build_model(spec: ModelSpec, seed: int = 42) -> BaseFinancialModel:
    """Instantiate a model implementation from a validated ModelSpec."""
    if spec.model_type == "logistic_regression":
        return LogisticRegressionModel(name=spec.name, seed=seed, **spec.params)
    if spec.model_type == "hist_gradient_boosting":
        return HistGradientBoostingModel(name=spec.name, seed=seed, **spec.params)
    if spec.model_type == "tabular_mlp":
        return TabularMLPModel(name=spec.name, seed=seed, **spec.params)
    raise ValueError(f"Unsupported model_type: {spec.model_type}")


__all__ = [
    "BaseFinancialModel",
    "CalibratedFinancialModel",
    "HistGradientBoostingModel",
    "LogisticRegressionModel",
    "TabularMLPModel",
    "build_model",
]
