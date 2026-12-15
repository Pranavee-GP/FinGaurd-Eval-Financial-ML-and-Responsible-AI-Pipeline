"""Leakage-safe temporal splitting and feature engineering pipeline for financial tabular data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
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
]

ENGINEERED_NUMERIC_FEATURES = [
    "loan_to_income_ratio",
    "savings_to_loan_ratio",
    "stress_interaction_dti_util",
]

CATEGORICAL_FEATURES = [
    "loan_purpose",
    "employment_status",
]

PROTECTED_AUDIT_COLUMNS = ["age_band", "region"]
TARGET_COLUMN = "default_flag"


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic financial ratio features without leaking target information."""
    enriched = df.copy()
    income = np.maximum(enriched["annual_income"].astype(float), 1.0)
    loan = np.maximum(enriched["loan_amount"].astype(float), 1.0)
    enriched["loan_to_income_ratio"] = loan / income
    enriched["savings_to_loan_ratio"] = enriched["savings_balance"].astype(float) / loan
    enriched["stress_interaction_dti_util"] = (
        enriched["debt_to_income"].astype(float) * enriched["credit_utilization"].astype(float)
    )
    return enriched


class FinancialPreprocessor:
    """Fit-on-train-only preprocessing pipeline for structured financial features.

    Explicitly excludes protected demographic columns from model inputs while keeping
    stable, human-readable feature names for attribution and audit reports.
    """

    def __init__(self) -> None:
        self.all_numeric = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
        self.all_categorical = CATEGORICAL_FEATURES
        self._transformer = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    self.all_numeric,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "onehot",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ),
                        ]
                    ),
                    self.all_categorical,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.feature_names_: list[str] = []
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> FinancialPreprocessor:
        enriched = add_domain_features(df)
        self._transformer.fit(enriched)
        self.feature_names_ = [str(name) for name in self._transformer.get_feature_names_out()]
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("FinancialPreprocessor must be fitted before calling transform().")
        enriched = add_domain_features(df)
        matrix = self._transformer.transform(enriched)
        return np.asarray(matrix, dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


@dataclass(frozen=True)
class DatasetSplits:
    """Immutable train/validation/test frames and transformed feature matrices."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocessor: FinancialPreprocessor
    feature_names: list[str]


def prepare_dataset_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    temporal_split: bool = True,
    seed: int = 42,
) -> DatasetSplits:
    """Split financial records cleanly and fit preprocessing strictly on train_df."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    if temporal_split:
        ordered = df.sort_values(["quarter_index", "application_id"]).reset_index(drop=True)
        n = len(ordered)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        train_df = ordered.iloc[:train_end].reset_index(drop=True)
        val_df = ordered.iloc[train_end:val_end].reset_index(drop=True)
        test_df = ordered.iloc[val_end:].reset_index(drop=True)
    else:
        train_df, temp_df = train_test_split(
            df,
            test_size=(val_ratio + test_ratio),
            stratify=df[TARGET_COLUMN],
            random_state=seed,
        )
        relative_test = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test,
            stratify=temp_df[TARGET_COLUMN],
            random_state=seed,
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

    preprocessor = FinancialPreprocessor()
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    return DatasetSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        preprocessor=preprocessor,
        feature_names=preprocessor.feature_names_,
    )
