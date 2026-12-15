"""One-command reproducible end-to-end demo for FinGuard Eval."""

from __future__ import annotations

from pathlib import Path

from finguard.config import ExperimentConfig
from finguard.evaluation.faithfulness import audit_explanation_faithfulness
from finguard.pipelines.runner import ExperimentRunner


def main() -> None:
    config = ExperimentConfig.from_yaml(Path("configs/baseline_experiment.yaml"))
    result = ExperimentRunner(config).run()
    print(f"Completed run: {result.run_id}")
    print(f"Best governed model: {result.best_model_name}")
    for m in result.models:
        tm = m.test_metrics
        print(
            f"  - {m.model_name:24s} | AUC={tm.roc_auc:.4f} | KS={tm.ks_statistic:.4f} | "
            f"ECE={tm.ece:.4f} | Gov={m.governance.overall_status} "
            f"({m.governance.gates_passed}/{m.governance.gates_total})"
        )

    # Demonstrate catching a hallucinated LLM explanation
    bad_narrative = (
        "Assessed default probability is 9.0% (Risk Tier: LOW). "
        "Decision was primarily driven by applicant's age_band and geographic region."
    )
    audit = audit_explanation_faithfulness(
        narrative=bad_narrative,
        expected_probability=0.52,
        expected_drivers=["credit_score", "debt_to_income", "delinquencies_24m"],
    )
    print("\nHallucinated explanation audit demo:")
    print(f"  Passed: {audit.passed}")
    for v in audit.violations:
        print(f"  Violation: {v}")


if __name__ == "__main__":
    main()
