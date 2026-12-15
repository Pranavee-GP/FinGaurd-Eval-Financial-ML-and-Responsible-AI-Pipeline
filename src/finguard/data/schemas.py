"""Pydantic data contracts and validation utilities for structured financial credit records."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

LoanPurpose = Literal[
    "working_capital",
    "equipment",
    "debt_consolidation",
    "mortgage",
    "auto",
    "education",
]
EmploymentStatus = Literal["full_time", "self_employed", "contract", "part_time"]
AgeBand = Literal["18_29", "30_44", "45_59", "60_plus"]
Region = Literal["north", "south", "east", "west"]


class CreditApplication(BaseModel):
    """Single structured financial credit application record for scoring or audit."""

    annual_income: float = Field(..., ge=5_000.0, le=5_000_000.0)
    loan_amount: float = Field(..., ge=500.0, le=2_000_000.0)
    debt_to_income: float = Field(..., ge=0.0, le=2.5)
    credit_score: int = Field(..., ge=300, le=850)
    credit_utilization: float = Field(..., ge=0.0, le=1.5)
    delinquencies_24m: int = Field(..., ge=0, le=24)
    inquiries_6m: int = Field(..., ge=0, le=20)
    account_age_months: int = Field(..., ge=1, le=600)
    savings_balance: float = Field(..., ge=0.0, le=10_000_000.0)
    macro_rate_index: float = Field(default=4.5, ge=0.0, le=20.0)
    loan_purpose: LoanPurpose = "working_capital"
    employment_status: EmploymentStatus = "full_time"

    # Audit-only metadata (excluded from model training to prevent protected-attribute leakage)
    age_band: AgeBand = "30_44"
    region: Region = "north"

    @field_validator("loan_amount")
    @classmethod
    def check_loan_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("loan_amount must be strictly positive.")
        return value

    def to_feature_dict(self) -> dict[str, float | int | str]:
        """Return model-input features excluding protected audit metadata."""
        return {
            "annual_income": self.annual_income,
            "loan_amount": self.loan_amount,
            "debt_to_income": self.debt_to_income,
            "credit_score": self.credit_score,
            "credit_utilization": self.credit_utilization,
            "delinquencies_24m": self.delinquencies_24m,
            "inquiries_6m": self.inquiries_6m,
            "account_age_months": self.account_age_months,
            "savings_balance": self.savings_balance,
            "macro_rate_index": self.macro_rate_index,
            "loan_purpose": self.loan_purpose,
            "employment_status": self.employment_status,
        }


class DatasetValidationSummary(BaseModel):
    """Structured data-quality gate report produced before model training."""

    row_count: int
    column_count: int
    missing_cells: int
    default_rate: float
    min_quarter: int
    max_quarter: int
    passed: bool
    issues: list[str] = Field(default_factory=list)


REQUIRED_COLUMNS = [
    "application_id",
    "quarter_index",
    "annual_income",
    "loan_amount",
    "debt_to_income",
    "credit_score",
    "credit_utilization",
    "delinquencies_24m",
    "inquiries_6m",
    "account_age_months",
    "savings_balance",
    "macro_rate_index",
    "loan_purpose",
    "employment_status",
    "age_band",
    "region",
    "default_flag",
]


def validate_dataframe(df: pd.DataFrame) -> DatasetValidationSummary:
    """Validate structured financial dataset schema, ranges, and null constraints."""
    issues: list[str] = []

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    missing_cells = int(df.isna().sum().sum())
    if missing_cells > 0:
        issues.append(f"Dataset contains {missing_cells} missing cells.")

    if not missing_cols:
        if (df["credit_score"] < 300).any() or (df["credit_score"] > 850).any():
            issues.append("credit_score outside [300, 850].")
        if (df["debt_to_income"] < 0).any() or (df["debt_to_income"] > 2.5).any():
            issues.append("debt_to_income outside [0.0, 2.5].")
        if (df["annual_income"] <= 0).any():
            issues.append("annual_income contains non-positive values.")
        if not set(df["default_flag"].unique()).issubset({0, 1}):
            issues.append("default_flag must be binary {0, 1}.")

    default_rate = float(df["default_flag"].mean()) if "default_flag" in df.columns else 0.0
    if default_rate <= 0.01 or default_rate >= 0.90:
        issues.append(f"Extreme class imbalance detected: default_rate={default_rate:.4f}")

    min_q = int(df["quarter_index"].min()) if "quarter_index" in df.columns else 0
    max_q = int(df["quarter_index"].max()) if "quarter_index" in df.columns else 0

    return DatasetValidationSummary(
        row_count=len(df),
        column_count=len(df.columns),
        missing_cells=missing_cells,
        default_rate=round(default_rate, 4),
        min_quarter=min_q,
        max_quarter=max_q,
        passed=len(issues) == 0,
        issues=issues,
    )
