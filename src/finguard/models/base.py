"""Abstract base interface for financial risk prediction models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseFinancialModel(ABC):
    """Common interface shared across classical ML, PyTorch DL, and calibrated wrappers."""

    model_type: str = "base"

    def __init__(self, name: str, seed: int = 42) -> None:
        self.name = name
        self.seed = seed
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> BaseFinancialModel:
        """Fit model parameters on training data."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated or raw default probabilities with shape ``(n_samples,)``."""

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions at the requested risk threshold."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.int64)

    @abstractmethod
    def feature_importances(
        self,
        feature_names: list[str],
        X_ref: np.ndarray | None = None,
        y_ref: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Return normalized non-negative global feature importances summing to ~1.0."""

    def local_feature_contributions(
        self,
        X_row: np.ndarray,
        feature_names: list[str],
        X_background: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        """Return signed approximate local drivers for a single row, sorted by |impact|.

        Subclasses may override with analytical gradients or linear coefficients.
        The default uses single-feature baseline-replacement sensitivity (exact occlusion).
        """
        row = np.asarray(X_row, dtype=np.float32).reshape(1, -1)
        baseline = (
            np.mean(X_background, axis=0, dtype=np.float32)
            if X_background is not None and len(X_background) > 0
            else np.zeros(row.shape[1], dtype=np.float32)
        )
        base_prob = float(self.predict_proba(row)[0])
        contributions: list[tuple[str, float]] = []
        for idx, name in enumerate(feature_names):
            perturbed = row.copy()
            perturbed[0, idx] = baseline[idx]
            perturbed_prob = float(self.predict_proba(perturbed)[0])
            contributions.append((name, round(base_prob - perturbed_prob, 5)))
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return contributions

    def metadata(self) -> dict[str, Any]:
        """Serializable metadata describing this model."""
        return {
            "name": self.name,
            "model_type": self.model_type,
            "seed": self.seed,
        }
