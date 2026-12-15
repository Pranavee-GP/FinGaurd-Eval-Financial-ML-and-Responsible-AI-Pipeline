"""Shared pytest fixtures for fast deterministic testing."""

from __future__ import annotations

import pandas as pd
import pytest

from finguard.data import DatasetSplits, generate_credit_risk_dataset, prepare_dataset_splits


@pytest.fixture(scope="session")
def sample_dataframe() -> pd.DataFrame:
    """Small deterministic financial dataset shared across unit tests."""
    return generate_credit_risk_dataset(n_samples=600, seed=123, macro_drift_strength=0.15)


@pytest.fixture(scope="session")
def sample_splits(sample_dataframe: pd.DataFrame) -> DatasetSplits:
    """Pre-split temporal training/validation/test matrices."""
    return prepare_dataset_splits(sample_dataframe, temporal_split=True, seed=123)
