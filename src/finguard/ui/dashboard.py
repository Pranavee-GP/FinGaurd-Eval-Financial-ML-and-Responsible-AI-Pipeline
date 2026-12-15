"""Streamlit Responsible AI & Financial ML Experimentation Dashboard.

Launch with:
    streamlit run src/finguard/ui/dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from finguard.config import ExperimentConfig, get_settings
from finguard.data.schemas import CreditApplication
from finguard.evaluation.faithfulness import (
    audit_explanation_faithfulness,
    generate_risk_explanation,
)
from finguard.pipelines.runner import ExperimentRunner, load_latest_report

st.set_page_config(page_title="FinGuard Eval — Responsible Financial AI", layout="wide")

settings = get_settings()
artifacts_dir = Path(settings.artifacts_dir)

st.title("FinGuard Eval — Governable Financial ML & Responsible AI Dashboard")
st.caption(
    "Model Risk Management, Probability Calibration, Subgroup Fairness, Out-of-Time Drift (PSI), "
    "and Composable Explanation Faithfulness Auditing."
)

with st.sidebar:
    st.header("Experiment Control")
    config_choice = st.selectbox(
        "Experiment Config",
        options=[
            "configs/baseline_experiment.yaml",
            "configs/calibration_ablation.yaml",
        ],
    )
    if st.button("Run Experiment Now", type="primary"):
        with st.spinner("Training classical + PyTorch models and running Responsible AI audits..."):
            exp_cfg = ExperimentConfig.from_yaml(config_choice)
            exp_cfg.artifacts_dir = str(artifacts_dir)
            ExperimentRunner(exp_cfg, settings=settings).run()
        st.success("Experiment completed and artifacts updated.")

report = load_latest_report(artifacts_dir)
if report is None:
    st.info("No experiment artifacts found yet. Click **Run Experiment Now** in the sidebar.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
best = next(m for m in report.models if m.model_name == report.best_model_name)
col1.metric("Best Governed Model", best.model_name)
col2.metric("Test ROC-AUC", f"{best.test_metrics.roc_auc:.4f}")
col3.metric("Test ECE (Calibration)", f"{best.test_metrics.ece:.4f}")
col4.metric(
    "Governance Status",
    f"{best.governance.overall_status} ({best.governance.gates_passed}/{best.governance.gates_total})",
)

tab_board, tab_gov, tab_slices, tab_live = st.tabs(
    ["Leaderboard & Calibration", "Governance & Drift", "Cohort Slices", "Live Score & Faithfulness Audit"]
)

with tab_board:
    rows = [
        {
            "Model": m.model_name,
            "Type": m.model_type,
            "ROC-AUC": m.test_metrics.roc_auc,
            "PR-AUC": m.test_metrics.pr_auc,
            "KS Stat": m.test_metrics.ks_statistic,
            "Brier": m.test_metrics.brier_score,
            "ECE": m.test_metrics.ece,
            "F1": m.test_metrics.f1,
            "Faithfulness": m.governance.explanation_faithfulness_rate,
            "Governance": m.governance.overall_status,
        }
        for m in report.models
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader(f"Reliability Curve Bins — {best.model_name}")
    cal_df = pd.DataFrame([b.model_dump() for b in best.test_metrics.calibration_bins])
    if not cal_df.empty:
        st.line_chart(cal_df.set_index("avg_confidence")[["empirical_rate"]])

with tab_gov:
    st.subheader("Automated Policy Gates")
    gates_df = pd.DataFrame([g.model_dump() for g in best.governance.gates])
    st.dataframe(gates_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Fairness Approval Rates ({best.governance.fairness.attribute})")
        st.bar_chart(pd.Series(best.governance.fairness.group_approval_rates))
    with c2:
        st.subheader("Out-of-Time Feature Drift (PSI)")
        st.bar_chart(pd.Series(best.governance.drift.feature_psi))

with tab_slices:
    st.subheader("Subgroup Error Analysis")
    slices_df = pd.DataFrame([s.model_dump() for s in best.slices])
    st.dataframe(slices_df, use_container_width=True)

with tab_live:
    st.subheader("Live Credit Scoring & Explanation Faithfulness Verifier")
    bundle_path = artifacts_dir / "latest_bundle.joblib"
    if not bundle_path.exists():
        st.warning("Model bundle missing. Re-run an experiment first.")
    else:
        bundle = joblib.load(bundle_path)
        lcol, rcol = st.columns(2)
        annual_income = lcol.number_input("Annual Income ($)", 15000.0, 500000.0, 82000.0, 1000.0)
        loan_amount = lcol.number_input("Loan Amount ($)", 2000.0, 500000.0, 28000.0, 1000.0)
        debt_to_income = lcol.slider("Debt-to-Income Ratio", 0.05, 1.20, 0.42, 0.01)
        credit_score = lcol.slider("Credit Score", 350, 850, 645, 5)
        credit_utilization = rcol.slider("Credit Utilization", 0.02, 1.10, 0.58, 0.01)
        delinquencies = rcol.slider("Delinquencies (24m)", 0, 10, 1, 1)
        savings_balance = rcol.number_input("Savings Balance ($)", 0.0, 500000.0, 9500.0, 500.0)
        loan_purpose = rcol.selectbox(
            "Loan Purpose",
            ["working_capital", "equipment", "debt_consolidation", "mortgage", "auto", "education"],
        )

        app_record = CreditApplication(
            annual_income=annual_income,
            loan_amount=loan_amount,
            debt_to_income=debt_to_income,
            credit_score=credit_score,
            credit_utilization=credit_utilization,
            delinquencies_24m=delinquencies,
            inquiries_6m=2,
            account_age_months=72,
            savings_balance=savings_balance,
            macro_rate_index=4.8,
            loan_purpose=loan_purpose,
            employment_status="full_time",
        )
        X_row = bundle["preprocessor"].transform(pd.DataFrame([app_record.to_feature_dict()]))
        prob = float(bundle["model"].predict_proba(X_row)[0])
        threshold = float(bundle["decision_threshold"])
        drivers = bundle["model"].local_feature_contributions(
            X_row[0],
            feature_names=bundle["feature_names"],
            X_background=bundle.get("background_sample"),
        )[:5]
        explanation = generate_risk_explanation(prob, drivers, decision_threshold=threshold, settings=settings)

        st.metric("Calibrated Default Probability", f"{prob:.2%}")
        narrative_input = st.text_area("Candidate Explanation (edit to test hallucination detection)", value=explanation.narrative)
        audit = audit_explanation_faithfulness(
            narrative=narrative_input,
            expected_probability=prob,
            expected_drivers=[n for n, _ in drivers[:3]],
            decision_threshold=threshold,
        )
        if audit.passed:
            st.success("Faithfulness & Compliance Audit: PASSED")
        else:
            st.error(f"Faithfulness & Compliance Audit: FAILED — {audit.violations}")
