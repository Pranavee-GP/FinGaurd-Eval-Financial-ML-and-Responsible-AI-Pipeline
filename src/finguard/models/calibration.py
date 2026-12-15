"""Post-hoc probability calibration (Platt sigmoid, isotonic, and temperature scaling)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from finguard.models.base import BaseFinancialModel


def _prob_to_logit(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class CalibratedFinancialModel(BaseFinancialModel):
    """Wraps any fitted BaseFinancialModel with out-of-sample probability calibration."""

    model_type = "calibrated_wrapper"

    def __init__(
        self,
        base_model: BaseFinancialModel,
        method: Literal["sigmoid", "isotonic", "temperature"] = "sigmoid",
    ) -> None:
        super().__init__(name=base_model.name, seed=base_model.seed)
        self.base_model = base_model
        self.method = method
        self.model_type = f"{base_model.model_type}+cal({method})"
        self._platt: LogisticRegression | None = None
        self._isotonic: IsotonicRegression | None = None
        self.temperature_: float = 1.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> CalibratedFinancialModel:
        if not self.base_model.is_fitted:
            self.base_model.fit(X_train, y_train, X_val=X_val, y_val=y_val)

        cal_X = X_val if (X_val is not None and len(X_val) > 0) else X_train
        cal_y = y_val if (y_val is not None and len(y_val) > 0) else y_train

        raw_probs = self.base_model.predict_proba(cal_X)
        raw_logits = _prob_to_logit(raw_probs)

        if self.method == "sigmoid":
            self._platt = LogisticRegression(C=1e4, max_iter=500, random_state=self.seed)
            self._platt.fit(raw_logits.reshape(-1, 1), cal_y)
        elif self.method == "isotonic":
            self._isotonic = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            self._isotonic.fit(raw_probs, cal_y)
        elif self.method == "temperature":
            # Deterministic grid + local refinement minimizing validation NLL
            coarse_grid = np.linspace(0.25, 5.0, 96)
            best_t = 1.0
            best_loss = float("inf")
            for candidate in coarse_grid:
                probs = _sigmoid(raw_logits / candidate)
                loss = float(log_loss(cal_y, probs, labels=[0, 1]))
                if loss < best_loss:
                    best_loss = loss
                    best_t = float(candidate)
            fine_grid = np.linspace(max(0.1, best_t - 0.1), best_t + 0.1, 41)
            for candidate in fine_grid:
                probs = _sigmoid(raw_logits / candidate)
                loss = float(log_loss(cal_y, probs, labels=[0, 1]))
                if loss < best_loss:
                    best_loss = loss
                    best_t = float(candidate)
            self.temperature_ = round(best_t, 4)
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError(f"Calibrated model '{self.name}' is not fitted.")
        raw_probs = self.base_model.predict_proba(X)
        raw_logits = _prob_to_logit(raw_probs)

        if self.method == "sigmoid" and self._platt is not None:
            calibrated = self._platt.predict_proba(raw_logits.reshape(-1, 1))[:, 1]
        elif self.method == "isotonic" and self._isotonic is not None:
            calibrated = self._isotonic.predict(raw_probs)
        elif self.method == "temperature":
            calibrated = _sigmoid(raw_logits / self.temperature_)
        else:
            calibrated = raw_probs

        return np.clip(np.asarray(calibrated, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    def feature_importances(
        self,
        feature_names: list[str],
        X_ref: np.ndarray | None = None,
        y_ref: np.ndarray | None = None,
    ) -> dict[str, float]:
        return self.base_model.feature_importances(feature_names, X_ref=X_ref, y_ref=y_ref)

    def local_feature_contributions(
        self,
        X_row: np.ndarray,
        feature_names: list[str],
        X_background: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        return self.base_model.local_feature_contributions(
            X_row,
            feature_names=feature_names,
            X_background=X_background,
        )

    def metadata(self) -> dict[str, Any]:
        meta = self.base_model.metadata()
        meta["calibrated"] = True
        meta["calibration_method"] = self.method
        if self.method == "temperature":
            meta["temperature"] = self.temperature_
        return meta
