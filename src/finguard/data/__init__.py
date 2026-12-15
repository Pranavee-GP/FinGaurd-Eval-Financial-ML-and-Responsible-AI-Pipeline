"""Financial dataset schemas, deterministic synthetic generator, and leakage-safe preprocessing."""

from finguard.data.generator import generate_credit_risk_dataset
from finguard.data.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROTECTED_AUDIT_COLUMNS,
    TARGET_COLUMN,
    DatasetSplits,
    FinancialPreprocessor,
    prepare_dataset_splits,
)
from finguard.data.schemas import CreditApplication, DatasetValidationSummary, validate_dataframe

__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "PROTECTED_AUDIT_COLUMNS",
    "TARGET_COLUMN",
    "CreditApplication",
    "DatasetSplits",
    "DatasetValidationSummary",
    "FinancialPreprocessor",
    "generate_credit_risk_dataset",
    "prepare_dataset_splits",
    "validate_dataframe",
]
