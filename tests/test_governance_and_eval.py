"""Tests for metrics (ECE, KS), fairness, PSI drift, and explanation faithfulness auditing."""

from __future__ import annotations

import numpy as np

from finguard.evaluation import (
    audit_explanation_faithfulness,
    compute_classification_metrics,
    compute_feature_psi,
    evaluate_fairness,
    generate_risk_explanation,
    ks_statistic,
)


def test_classification_metrics_and_ks_bounds() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.08, 0.12, 0.18, 0.25, 0.72, 0.81, 0.88, 0.94])
    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert metrics.roc_auc == 1.0
    assert ks_statistic(y_true, y_prob) == 1.0
    assert 0.0 <= metrics.ece <= 1.0
    assert metrics.f1 == 1.0


def test_psi_detects_distribution_shift(sample_splits) -> None:
    same_drift = compute_feature_psi(
        sample_splits.train_df,
        sample_splits.train_df,
        features=["credit_score", "debt_to_income"],
    )
    assert same_drift.max_psi < 0.01

    shifted = sample_splits.test_df.copy()
    shifted["debt_to_income"] = shifted["debt_to_income"] + 0.55
    high_drift = compute_feature_psi(
        sample_splits.train_df,
        shifted,
        features=["debt_to_income"],
        drift_threshold=0.25,
    )
    assert "debt_to_income" in high_drift.drifted_features
    assert high_drift.feature_psi["debt_to_income"] > 0.25


def test_fairness_report_valid_ranges(sample_splits) -> None:
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.05, 0.80, size=len(sample_splits.test_df))
    report = evaluate_fairness(
        sample_splits.test_df,
        sample_splits.y_test,
        probs,
        attribute="age_band",
        threshold=0.35,
    )
    assert 0.0 <= report.demographic_parity_diff <= 1.0
    assert 0.0 <= report.disparate_impact_ratio <= 1.0


def test_faithfulness_auditor_passes_grounded_and_catches_hallucinations() -> None:
    drivers = [("debt_to_income", 0.42), ("credit_score", -0.35), ("delinquencies_24m", 0.22)]
    good = generate_risk_explanation(probability=0.52, top_drivers=drivers, decision_threshold=0.35)
    good_audit = audit_explanation_faithfulness(
        narrative=good.narrative,
        expected_probability=0.52,
        expected_drivers=[d[0] for d in drivers],
        decision_threshold=0.35,
    )
    assert good_audit.passed is True
    assert good_audit.violations == []

    # Hallucinated probability + wrong risk tier + prohibited demographic rationale
    hallucinated = (
        "Assessed default probability is 8.5% (Risk Tier: LOW). "
        "The score was reduced due to the applicant's age_band and geographic region."
    )
    bad_audit = audit_explanation_faithfulness(
        narrative=hallucinated,
        expected_probability=0.52,
        expected_drivers=[d[0] for d in drivers],
        decision_threshold=0.35,
    )
    assert bad_audit.passed is False
    assert bad_audit.probability_grounded is False
    assert bad_audit.tier_grounded is False
    assert bad_audit.no_prohibited_rationale is False
    assert len(bad_audit.violations) >= 3
