"""Deterministic synthetic structured financial credit-risk dataset generator.

Generates temporally ordered credit applications across 12 fiscal quarters with realistic
non-linear default risk interactions (DTI x utilization, credit score, delinquencies,
macro interest-rate regime shifts) plus audit-only demographic cohorts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOAN_PURPOSES = np.array(
    ["working_capital", "equipment", "debt_consolidation", "mortgage", "auto", "education"]
)
LOAN_PURPOSE_PROBS = np.array([0.24, 0.14, 0.24, 0.16, 0.12, 0.10])

EMPLOYMENT_STATUSES = np.array(["full_time", "self_employed", "contract", "part_time"])
EMPLOYMENT_PROBS = np.array([0.58, 0.18, 0.14, 0.10])

AGE_BANDS = np.array(["18_29", "30_44", "45_59", "60_plus"])
AGE_PROBS = np.array([0.22, 0.36, 0.27, 0.15])

REGIONS = np.array(["north", "south", "east", "west"])
REGION_PROBS = np.array([0.26, 0.24, 0.25, 0.25])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def generate_credit_risk_dataset(
    n_samples: int = 4500,
    seed: int = 42,
    macro_drift_strength: float = 0.18,
) -> pd.DataFrame:
    """Create a reproducible, temporally ordered credit-risk dataset.

    Args:
        n_samples: Number of credit applications to generate.
        seed: Random seed for full determinism.
        macro_drift_strength: Mild out-of-time macroeconomic shift across later quarters
            (0.0 = stationary, higher values simulate rising rates and tighter credit).

    Returns:
        Validated DataFrame ordered chronologically by ``quarter_index``.
    """
    rng = np.random.default_rng(seed)

    # 12 fiscal quarters (Q1..Q12) sorted chronologically to support out-of-time validation
    quarter_index = np.sort(rng.integers(1, 13, size=n_samples))
    time_progress = (quarter_index - 1.0) / 11.0  # 0.0 -> 1.0

    # Protected audit-only cohorts (NOT used by models, used strictly for Responsible AI audits)
    age_band = rng.choice(AGE_BANDS, size=n_samples, p=AGE_PROBS)
    region = rng.choice(REGIONS, size=n_samples, p=REGION_PROBS)

    # Structured financial features with realistic correlations
    age_income_shift = np.select(
        [age_band == "18_29", age_band == "30_44", age_band == "45_59"],
        [-0.18, 0.08, 0.14],
        default=0.02,
    )
    annual_income = np.exp(rng.normal(11.10 + age_income_shift, 0.45, size=n_samples))
    annual_income = np.clip(annual_income, 18_000.0, 650_000.0)

    loan_purpose = rng.choice(LOAN_PURPOSES, size=n_samples, p=LOAN_PURPOSE_PROBS)
    employment_status = rng.choice(EMPLOYMENT_STATUSES, size=n_samples, p=EMPLOYMENT_PROBS)

    purpose_loan_mult = np.select(
        [
            loan_purpose == "mortgage",
            loan_purpose == "working_capital",
            loan_purpose == "equipment",
            loan_purpose == "debt_consolidation",
        ],
        [2.3, 0.95, 0.80, 0.55],
        default=0.40,
    )
    loan_amount = np.clip(
        annual_income * purpose_loan_mult * rng.uniform(0.20, 0.65, size=n_samples),
        2_000.0,
        950_000.0,
    )

    # Macroeconomic benchmark rate rises smoothly over later quarters when drift > 0
    macro_rate_index = np.clip(
        3.25 + macro_drift_strength * 6.5 * time_progress + rng.normal(0.0, 0.25, size=n_samples),
        1.0,
        12.0,
    )

    # Credit profile features
    base_credit = rng.normal(690.0, 72.0, size=n_samples)
    credit_score = np.clip(
        np.round(base_credit - macro_drift_strength * 18.0 * time_progress),
        340,
        850,
    ).astype(int)

    debt_to_income = np.clip(
        0.24
        + 0.16 * (loan_amount / (annual_income + 1.0))
        + macro_drift_strength * 0.12 * time_progress
        + rng.normal(0.0, 0.10, size=n_samples),
        0.04,
        1.45,
    )

    credit_utilization = np.clip(
        0.38
        + 0.35 * ((700.0 - credit_score) / 250.0)
        + macro_drift_strength * 0.10 * time_progress
        + rng.normal(0.0, 0.16, size=n_samples),
        0.01,
        1.15,
    )

    delinq_rate = np.clip(0.15 + 1.35 * np.maximum(0.0, (680.0 - credit_score) / 200.0), 0.05, 4.0)
    delinquencies_24m = np.clip(rng.poisson(delinq_rate), 0, 12).astype(int)

    inquiries_6m = np.clip(
        rng.poisson(0.9 + 1.1 * np.maximum(0.0, credit_utilization - 0.55)),
        0,
        12,
    ).astype(int)

    age_account_base = np.select(
        [age_band == "18_29", age_band == "30_44", age_band == "45_59"],
        [36.0, 96.0, 156.0],
        default=210.0,
    )
    account_age_months = np.clip(
        np.round(age_account_base + rng.normal(0.0, 28.0, size=n_samples)),
        6,
        420,
    ).astype(int)

    savings_balance = np.clip(
        annual_income * rng.lognormal(-1.45, 0.75, size=n_samples),
        0.0,
        1_200_000.0,
    )

    # Non-linear ground-truth default risk log-odds (purely economic fundamentals + macro stress)
    emp_risk = np.select(
        [
            employment_status == "full_time",
            employment_status == "self_employed",
            employment_status == "contract",
        ],
        [-0.25, 0.22, 0.30],
        default=0.45,
    )
    purpose_risk = np.select(
        [
            loan_purpose == "mortgage",
            loan_purpose == "debt_consolidation",
            loan_purpose == "working_capital",
        ],
        [-0.30, 0.35, 0.12],
        default=0.0,
    )

    loan_to_income = loan_amount / (annual_income + 1.0)
    savings_buffer = np.log1p(savings_balance / (loan_amount + 1.0))

    logit = (
        -1.55
        - 1.45 * ((credit_score - 660.0) / 100.0)
        + 2.40 * (debt_to_income - 0.35)
        + 1.65 * (credit_utilization - 0.45)
        + 0.95 * np.maximum(0.0, debt_to_income - 0.45) * np.maximum(0.0, credit_utilization - 0.50)
        + 0.52 * delinquencies_24m
        + 0.18 * inquiries_6m
        + 0.42 * loan_to_income
        - 0.65 * savings_buffer
        - 0.22 * np.log1p(account_age_months / 24.0)
        + 0.16 * (macro_rate_index - 4.0)
        + emp_risk
        + purpose_risk
        + rng.normal(0.0, 0.35, size=n_samples)
    )

    default_prob = _sigmoid(logit)
    default_flag = (rng.uniform(0.0, 1.0, size=n_samples) < default_prob).astype(int)

    df = pd.DataFrame(
        {
            "application_id": [f"APP-{i:06d}" for i in range(1, n_samples + 1)],
            "quarter_index": quarter_index,
            "annual_income": np.round(annual_income, 2),
            "loan_amount": np.round(loan_amount, 2),
            "debt_to_income": np.round(debt_to_income, 4),
            "credit_score": credit_score,
            "credit_utilization": np.round(credit_utilization, 4),
            "delinquencies_24m": delinquencies_24m,
            "inquiries_6m": inquiries_6m,
            "account_age_months": account_age_months,
            "savings_balance": np.round(savings_balance, 2),
            "macro_rate_index": np.round(macro_rate_index, 3),
            "loan_purpose": loan_purpose,
            "employment_status": employment_status,
            "age_band": age_band,
            "region": region,
            "default_flag": default_flag,
        }
    )
    return df.reset_index(drop=True)
