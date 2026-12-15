"""Classical scikit-learn models for structured financial credit risk."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from finguard.models.base import BaseFinancialModel


def _normalize_importances(names: list[str], scores: np.ndarray) -> dict[str, float]:
    clipped = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    total = float(clipped.sum())
    if total <= 1e-12:
        uniform = 1.0 / max(len(names), 1)
        return {name: round(uniform, 5) for name in names}
    normalized = clipped / total
    pairs = sorted(zip(names, normalized), key=lambda item: item[1], reverse=True)
    return {name: round(float(val), 5) for name, val in pairs}


class LogisticRegressionModel(BaseFinancialModel):
    """Interpretable L2-regularized logistic regression credit-risk baseline."""

    model_type = "logistic_regression"

    def __init__(
        self,
        name: str = "logistic_regression",
        seed: int = 42,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str | dict[int, float] | None = "balanced",
    ) -> None:
        super().__init__(name=name, seed=seed)
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self._estimator = LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=seed,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> LogisticRegressionModel:
        self._estimator.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Model '{self.name}' must be fitted before predict_proba().")
        probs = self._estimator.predict_proba(X)[:, 1]
        return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def feature_importances(
        self,
        feature_names: list[str],
        X_ref: np.ndarray | None = None,
        y_ref: np.ndarray | None = None,
    ) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError(f"Model '{self.name}' is not fitted.")
        coefs = np.abs(self._estimator.coef_.ravel())
        return _normalize_importances(feature_names, coefs)

    def local_feature_contributions(
        self,
        X_row: np.ndarray,
        feature_names: list[str],
        X_background: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        row = np.asarray(X_row, dtype=np.float64).ravel()
        coefs = self._estimator.coef_.ravel()
        # Exact standardized log-odds contribution per feature
        contributions = [
            (name, round(float(val * coef), 5))
            for name, val, coef in zip(feature_names, row, coefs)
        ]
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return contributions

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "C": self.C,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
        }


class HistGradientBoostingModel(BaseFinancialModel):
    """Histogram-based gradient boosted decision trees for non-linear tabular risk."""

    model_type = "hist_gradient_boosting"

    def __init__(
        self,
        name: str = "hist_gradient_boosting",
        seed: int = 42,
        max_depth: int = 5,
        learning_rate: float = 0.06,
        max_iter: int = 160,
        min_samples_leaf: int = 25,
        l2_regularization: float = 0.1,
    ) -> None:
        super().__init__(name=name, seed=seed)
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self._estimator = HistGradientBoostingClassifier(
            max_depth=max_depth,
            learning_rate=learning_rate,
            max_iter=max_iter,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=seed,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> HistGradientBoostingModel:
        self._estimator.fit(X_train, y_train)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Model '{self.name}' must be fitted before predict_proba().")
        probs = self._estimator.predict_proba(X)[:, 1]
        return np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def feature_importances(
        self,
        feature_names: list[str],
        X_ref: np.ndarray | None = None,
        y_ref: np.ndarray | None = None,
    ) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError(f"Model '{self.name}' is not fitted.")
        if X_ref is None or y_ref is None or len(X_ref) == 0:
            uniform = 1.0 / max(len(feature_names), 1)
            return {name: round(uniform, 5) for name in feature_names}
        perm = permutation_importance(
            self._estimator,
            X_ref,
            y_ref,
            n_repeats=5,
            scoring="roc_auc",
            random_state=self.seed,
        )
        return _normalize_importances(feature_names, perm.importances_mean)

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_regularization": self.l2_regularization,
        }
