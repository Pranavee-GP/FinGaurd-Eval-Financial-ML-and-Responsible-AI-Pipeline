"""Quantitative ML metrics, cohort slicing, Responsible AI governance, and explanation verification."""

from finguard.evaluation.faithfulness import (
    ExplanationAuditResult,
    RiskExplanation,
    audit_explanation_faithfulness,
    generate_risk_explanation,
    risk_tier_from_probability,
)
from finguard.evaluation.governance import (
    DriftReport,
    FairnessReport,
    GovernanceAuditReport,
    compute_feature_psi,
    evaluate_fairness,
    run_governance_audit,
)
from finguard.evaluation.metrics import (
    CalibrationBin,
    ClassificationMetrics,
    compute_classification_metrics,
    expected_calibration_error,
    ks_statistic,
)
from finguard.evaluation.slicing import SliceMetric, evaluate_slices

__all__ = [
    "CalibrationBin",
    "ClassificationMetrics",
    "DriftReport",
    "ExplanationAuditResult",
    "FairnessReport",
    "GovernanceAuditReport",
    "RiskExplanation",
    "SliceMetric",
    "audit_explanation_faithfulness",
    "compute_classification_metrics",
    "compute_feature_psi",
    "evaluate_fairness",
    "evaluate_slices",
    "expected_calibration_error",
    "generate_risk_explanation",
    "ks_statistic",
    "risk_tier_from_probability",
    "run_governance_audit",
]
