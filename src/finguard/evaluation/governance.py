"""Responsible AI governance auditing: fairness, out-of-time drift (PSI), and policy gates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from finguard.config import GovernanceThresholds
from finguard.evaluation.metrics import ClassificationMetrics


class FairnessReport(BaseModel):
    """Group fairness diagnostics across an audit-only protected attribute."""

    attribute: str
    group_approval_rates: dict[str, float]
    group_tpr_rates: dict[str, float]
    demographic_parity_diff: float
    equal_opportunity_diff: float
    disparate_impact_ratio: float


class DriftReport(BaseModel):
    """Population Stability Index (PSI) drift report between train and out-of-time test splits."""

    feature_psi: dict[str, float]
    max_psi: float
    drifted_features: list[str]


class PolicyGateResult(BaseModel):
    """Single automated governance gate check."""

    gate_name: str
    observed: float
    threshold: str
    passed: bool
    severity: str = "blocking"


class GovernanceAuditReport(BaseModel):
    """Unified Responsible AI governance verdict for a financial model candidate."""

    overall_status: str  # PASS | REVIEW_REQUIRED | FAIL
    gates_passed: int
    gates_total: int
    fairness: FairnessReport
    drift: DriftReport
    explanation_faithfulness_rate: float
    gates: list[PolicyGateResult] = Field(default_factory=list)


def evaluate_fairness(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    attribute: str = "age_band",
    threshold: float = 0.35,
) -> FairnessReport:
    """Compute approval-rate parity, equal opportunity gap, and disparate impact ratio.

    In credit lending, ``approval`` corresponds to ``predicted_default == 0`` (prob < threshold).
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    y_pred_default = (probs >= threshold).astype(np.int64)
    approved = 1 - y_pred_default

    if attribute not in df.columns:
        raise ValueError(f"Fairness attribute '{attribute}' not present in DataFrame.")

    approval_rates: dict[str, float] = {}
    tpr_rates: dict[str, float] = {}

    for group in sorted(df[attribute].astype(str).unique()):
        mask = (df[attribute].astype(str) == group).to_numpy()
        if int(mask.sum()) == 0:
            continue
        approval_rates[group] = round(float(approved[mask].mean()), 4)

        # True positive rate for credit-worthy applicants (y_true == 0 -> approved == 1)
        creditworthy_mask = mask & (y_t == 0)
        if int(creditworthy_mask.sum()) > 0:
            tpr_rates[group] = round(float(approved[creditworthy_mask].mean()), 4)

    app_vals = list(approval_rates.values()) or [1.0]
    tpr_vals = list(tpr_rates.values()) or [1.0]

    dp_diff = max(app_vals) - min(app_vals)
    eo_diff = max(tpr_vals) - min(tpr_vals)
    di_ratio = min(app_vals) / max(max(app_vals), 1e-6)

    return FairnessReport(
        attribute=attribute,
        group_approval_rates=approval_rates,
        group_tpr_rates=tpr_rates,
        demographic_parity_diff=round(float(dp_diff), 4),
        equal_opportunity_diff=round(float(eo_diff), 4),
        disparate_impact_ratio=round(float(di_ratio), 4),
    )


def compute_feature_psi(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str],
    n_bins: int = 10,
    drift_threshold: float = 0.25,
) -> DriftReport:
    """Compute Population Stability Index (PSI) for numeric financial features.

    Standard finance interpretation: PSI < 0.10 stable, 0.10–0.25 moderate shift, > 0.25 significant drift.
    """
    psi_scores: dict[str, float] = {}
    eps = 1e-4

    for feat in features:
        if feat not in reference_df.columns or feat not in current_df.columns:
            continue
        ref_vals = reference_df[feat].dropna().to_numpy(dtype=np.float64)
        cur_vals = current_df[feat].dropna().to_numpy(dtype=np.float64)
        if len(ref_vals) < 10 or len(cur_vals) < 10:
            psi_scores[feat] = 0.0
            continue

        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(ref_vals, quantiles))
        if len(edges) < 3:
            psi_scores[feat] = 0.0
            continue
        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts, _ = np.histogram(ref_vals, bins=edges)
        cur_counts, _ = np.histogram(cur_vals, bins=edges)

        ref_pct = np.maximum(ref_counts / max(ref_counts.sum(), 1), eps)
        cur_pct = np.maximum(cur_counts / max(cur_counts.sum(), 1), eps)

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        psi_scores[feat] = round(max(psi, 0.0), 4)

    max_psi = max(psi_scores.values()) if psi_scores else 0.0
    drifted = [feat for feat, val in psi_scores.items() if val > drift_threshold]
    return DriftReport(
        feature_psi=psi_scores,
        max_psi=round(max_psi, 4),
        drifted_features=sorted(drifted),
    )


def run_governance_audit(
    metrics: ClassificationMetrics,
    fairness: FairnessReport,
    drift: DriftReport,
    explanation_faithfulness_rate: float,
    thresholds: GovernanceThresholds,
) -> GovernanceAuditReport:
    """Evaluate all automated Responsible AI gates and emit a deterministic governance verdict."""
    gates = [
        PolicyGateResult(
            gate_name="discrimination_roc_auc",
            observed=metrics.roc_auc,
            threshold=f">= {thresholds.min_roc_auc:.2f}",
            passed=metrics.roc_auc >= thresholds.min_roc_auc,
            severity="blocking",
        ),
        PolicyGateResult(
            gate_name="probability_calibration_ece",
            observed=metrics.ece,
            threshold=f"<= {thresholds.max_ece:.2f}",
            passed=metrics.ece <= thresholds.max_ece,
            severity="blocking",
        ),
        PolicyGateResult(
            gate_name="fairness_demographic_parity_diff",
            observed=fairness.demographic_parity_diff,
            threshold=f"<= {thresholds.max_demographic_parity_diff:.2f}",
            passed=fairness.demographic_parity_diff <= thresholds.max_demographic_parity_diff,
            severity="advisory",
        ),
        PolicyGateResult(
            gate_name="fairness_equal_opportunity_diff",
            observed=fairness.equal_opportunity_diff,
            threshold=f"<= {thresholds.max_equal_opportunity_diff:.2f}",
            passed=fairness.equal_opportunity_diff <= thresholds.max_equal_opportunity_diff,
            severity="advisory",
        ),
        PolicyGateResult(
            gate_name="fairness_disparate_impact_ratio",
            observed=fairness.disparate_impact_ratio,
            threshold=f">= {thresholds.min_disparate_impact_ratio:.2f}",
            passed=fairness.disparate_impact_ratio >= thresholds.min_disparate_impact_ratio,
            severity="advisory",
        ),
        PolicyGateResult(
            gate_name="out_of_time_drift_max_psi",
            observed=drift.max_psi,
            threshold=f"<= {thresholds.max_feature_psi:.2f}",
            passed=drift.max_psi <= thresholds.max_feature_psi,
            severity="advisory",
        ),
        PolicyGateResult(
            gate_name="composable_explanation_faithfulness",
            observed=round(explanation_faithfulness_rate, 4),
            threshold=">= 0.95",
            passed=explanation_faithfulness_rate >= 0.95,
            severity="blocking",
        ),
    ]

    blocking_failed = any(not gate.passed and gate.severity == "blocking" for gate in gates)
    advisory_failed = any(not gate.passed and gate.severity != "blocking" for gate in gates)

    if blocking_failed:
        status = "FAIL"
    elif advisory_failed:
        status = "REVIEW_REQUIRED"
    else:
        status = "PASS"

    return GovernanceAuditReport(
        overall_status=status,
        gates_passed=sum(1 for g in gates if g.passed),
        gates_total=len(gates),
        fairness=fairness,
        drift=drift,
        explanation_faithfulness_rate=round(explanation_faithfulness_rate, 4),
        gates=gates,
    )
