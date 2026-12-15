"""Tests for financial data generation, Pydantic schema contracts, and leakage-safe splitting."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from finguard.data import (
    PROTECTED_AUDIT_COLUMNS,
    CreditApplication,
    generate_credit_risk_dataset,
    prepare_dataset_splits,
    validate_dataframe,
)


def test_dataset_generation_is_deterministic() -> None:
    df1 = generate_credit_risk_dataset(n_samples=300, seed=7)
    df2 = generate_credit_risk_dataset(n_samples=300, seed=7)
    assert df1.equals(df2)
    summary = validate_dataframe(df1)
    assert summary.passed is True
    assert summary.missing_cells == 0
    assert summary.row_count == 300


def test_temporal_split_prevents_future_leakage(sample_dataframe) -> None:
    splits = prepare_dataset_splits(sample_dataframe, temporal_split=True, seed=42)
    assert splits.train_df["quarter_index"].max() <= splits.val_df["quarter_index"].min()
    assert splits.val_df["quarter_index"].max() <= splits.test_df["quarter_index"].min()
    assert splits.X_train.shape[1] == len(splits.feature_names)
    assert not np.isnan(splits.X_train).any()
    assert not np.isnan(splits.X_test).any()


def test_protected_attributes_excluded_from_model_features(sample_splits) -> None:
    for protected in PROTECTED_AUDIT_COLUMNS:
        assert all(protected not in feat for feat in sample_splits.feature_names)


def test_credit_application_schema_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        CreditApplication(
            annual_income=60_000.0,
            loan_amount=10_000.0,
            debt_to_income=0.35,
            credit_score=999,  # invalid > 850
            credit_utilization=0.40,
            delinquencies_24m=0,
            inquiries_6m=1,
            account_age_months=48,
            savings_balance=5_000.0,
        )
