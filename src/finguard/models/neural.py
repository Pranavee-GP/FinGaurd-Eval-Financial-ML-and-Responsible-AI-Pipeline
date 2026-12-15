"""PyTorch Tabular Multi-Layer Perceptron for structured financial risk modeling."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from finguard.models.base import BaseFinancialModel


class _TabularRiskNet(nn.Module):
    """Feed-forward tabular network with BatchNorm, SiLU activations, and Dropout."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class TabularMLPModel(BaseFinancialModel):
    """Deterministic CPU-friendly PyTorch tabular classifier with validation early stopping."""

    model_type = "tabular_mlp"

    def __init__(
        self,
        name: str = "pytorch_tabular_mlp",
        seed: int = 42,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.20,
        learning_rate: float = 0.003,
        epochs: int = 22,
        batch_size: int = 128,
        weight_decay: float = 0.0005,
        patience: int = 6,
    ) -> None:
        super().__init__(name=name, seed=seed)
        self.hidden_dims = hidden_dims or [64, 32]
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.patience = patience
        self.device = torch.device("cpu")
        self._net: _TabularRiskNet | None = None
        self.training_history_: list[dict[str, float]] = []

    def _seed_everything(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> TabularMLPModel:
        self._seed_everything()
        X_tr = torch.tensor(np.asarray(X_train, dtype=np.float32), device=self.device)
        y_tr = torch.tensor(np.asarray(y_train, dtype=np.float32), device=self.device)

        input_dim = X_tr.shape[1]
        self._net = _TabularRiskNet(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

        pos_count = float(y_tr.sum().item())
        neg_count = float(len(y_tr) - pos_count)
        pos_weight_val = min(max(neg_count / max(pos_count, 1.0), 1.0), 4.0)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=self.device)
        )
        optimizer = torch.optim.AdamW(
            self._net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        generator = torch.Generator().manual_seed(self.seed)
        # Drop last only if batch has size 1 (BatchNorm1d requires >1 sample per training step)
        drop_last = (len(X_tr) % self.batch_size) == 1
        loader = DataLoader(
            TensorDataset(X_tr, y_tr),
            batch_size=min(self.batch_size, max(len(X_tr), 2)),
            shuffle=True,
            drop_last=drop_last,
            generator=generator,
        )

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        X_va = torch.tensor(np.asarray(X_val, dtype=np.float32), device=self.device) if has_val else None
        y_va = torch.tensor(np.asarray(y_val, dtype=np.float32), device=self.device) if has_val else None

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self._net.state_dict())
        stale_epochs = 0
        self.training_history_ = []

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            batch_losses: list[float] = []
            for xb, yb in loader:
                if len(xb) < 2:
                    continue
                optimizer.zero_grad()
                logits = self._net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=2.0)
                optimizer.step()
                batch_losses.append(float(loss.item()))

            train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0
            record: dict[str, float] = {"epoch": float(epoch), "train_loss": round(train_loss, 5)}

            if has_val and X_va is not None and y_va is not None:
                self._net.eval()
                with torch.no_grad():
                    val_logits = self._net(X_va)
                    val_loss = float(criterion(val_logits, y_va).item())
                record["val_loss"] = round(val_loss, 5)
                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self._net.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        self.training_history_.append(record)
                        break

            self.training_history_.append(record)

        if has_val:
            self._net.load_state_dict(best_state)
        self._net.eval()
        self.is_fitted = True
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._net is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before prediction.")
        self._net.eval()
        X_tensor = torch.tensor(np.asarray(X, dtype=np.float32), device=self.device)
        with torch.no_grad():
            logits = self._net(X_tensor).cpu().numpy()
        return np.asarray(logits, dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = np.clip(self.predict_logits(X), -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        return np.clip(probs, 1e-6, 1.0 - 1e-6)

    def feature_importances(
        self,
        feature_names: list[str],
        X_ref: np.ndarray | None = None,
        y_ref: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute input-gradient saliency averaged across reference samples."""
        if not self.is_fitted or self._net is None:
            raise RuntimeError(f"Model '{self.name}' is not fitted.")
        if X_ref is None or len(X_ref) == 0:
            uniform = 1.0 / max(len(feature_names), 1)
            return {name: round(uniform, 5) for name in feature_names}

        self._net.eval()
        sample = np.asarray(X_ref[: min(len(X_ref), 512)], dtype=np.float32)
        x_tensor = torch.tensor(sample, device=self.device, requires_grad=True)
        logits = self._net(x_tensor)
        logits.sum().backward()
        grads = x_tensor.grad.detach().abs().mean(dim=0).cpu().numpy()

        total = float(grads.sum())
        if total <= 1e-12:
            uniform = 1.0 / max(len(feature_names), 1)
            return {name: round(uniform, 5) for name in feature_names}
        normalized = grads / total
        pairs = sorted(zip(feature_names, normalized), key=lambda item: item[1], reverse=True)
        return {name: round(float(val), 5) for name, val in pairs}

    def local_feature_contributions(
        self,
        X_row: np.ndarray,
        feature_names: list[str],
        X_background: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        """Gradient x Input local attribution for a single tabular application."""
        if not self.is_fitted or self._net is None:
            raise RuntimeError(f"Model '{self.name}' is not fitted.")
        self._net.eval()
        row = np.asarray(X_row, dtype=np.float32).reshape(1, -1)
        x_tensor = torch.tensor(row, device=self.device, requires_grad=True)
        logit = self._net(x_tensor)[0]
        logit.backward()
        grad_x_input = (x_tensor.grad.detach() * x_tensor.detach()).cpu().numpy().ravel()
        contributions = [
            (name, round(float(score), 5))
            for name, score in zip(feature_names, grad_x_input)
        ]
        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        return contributions

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "epochs_run": len(self.training_history_),
            "batch_size": self.batch_size,
        }
