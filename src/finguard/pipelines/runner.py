"""End-to-end reproducible financial ML experimentation and Responsible AI audit runner."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import BaseModel

from finguard.config import ExperimentConfig, RuntimeSettings, get_settings
from finguard.data import (
    NUMERIC_FEATURES,
    DatasetValidationSummary,
    generate_credit_risk_dataset,
    prepare_dataset_splits,
    validate_dataframe,
)
from finguard.evaluation import (
    ClassificationMetrics,
    GovernanceAuditReport,
    SliceMetric,
    audit_explanation_faithfulness,
    compute_classification_metrics,
    compute_feature_psi,
    evaluate_fairness,
    evaluate_slices,
    generate_risk_explanation,
    run_governance_audit,
)
from finguard.models import BaseFinancialModel, CalibratedFinancialModel, build_model
from finguard.pipelines.registry import ExperimentRegistry, RunSummary


class ModelRunReport(BaseModel):
    """Complete evaluation & governance output for a single model in an experiment."""

    model_name: str
    model_type: str
    calibrated: bool
    calibration_method: str | None
    train_seconds: float
    validation_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    top_feature_importances: dict[str, float]
    slices: list[SliceMetric]
    governance: GovernanceAuditReport
    metadata: dict[str, Any]


class ExperimentResult(BaseModel):
    """Full serializable output of a multi-model financial ML experiment run."""

    run_id: str
    experiment_name: str
    description: str
    timestamp_utc: str
    seed: int
    data_validation: DatasetValidationSummary
    split_sizes: dict[str, int]
    best_model_name: str
    models: list[ModelRunReport]
    report_path: str
    bundle_path: str


def _render_markdown_summary(result: ExperimentResult) -> str:
    lines = [
        f"# FinGuard Eval Report — `{result.experiment_name}`",
        "",
        f"- **Run ID:** `{result.run_id}`",
        f"- **Timestamp (UTC):** {result.timestamp_utc}",
        f"- **Seed:** `{result.seed}`",
        f"- **Splits:** Train={result.split_sizes['train']}, Val={result.split_sizes['val']}, Test={result.split_sizes['test']}",
        f"- **Best Model:** `{result.best_model_name}`",
        "",
        "## Test Set Leaderboard & Governance Verdict",
        "",
        "| Model | Type | ROC-AUC | PR-AUC | KS Stat | Brier | ECE | Faithfulness | Governance |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for m in result.models:
        tm = m.test_metrics
        gov = m.governance
        lines.append(
            f"| `{m.model_name}` | `{m.model_type}` | {tm.roc_auc:.4f} | {tm.pr_auc:.4f} | "
            f"{tm.ks_statistic:.4f} | {tm.brier_score:.4f} | {tm.ece:.4f} | "
            f"{gov.explanation_faithfulness_rate:.2%} | **{gov.overall_status}** ({gov.gates_passed}/{gov.gates_total}) |"
        )
    lines.append("")
    return "\n".join(lines)


class ExperimentRunner:
    """Executes YAML-configured financial ML experiments with full Responsible AI auditing."""

    def __init__(
        self,
        config: ExperimentConfig,
        settings: RuntimeSettings | None = None,
    ) -> None:
        self.config = config
        self.settings = settings or get_settings()
        self.artifacts_dir = Path(config.artifacts_dir)
        self.registry = ExperimentRegistry(self.artifacts_dir)

    def run(self) -> ExperimentResult:
        """Train, calibrate, evaluate, audit, and persist all configured models."""
        timestamp = datetime.now(timezone.utc)
        run_id = f"{self.config.experiment_name}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
        run_dir = self.artifacts_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # 1. Deterministic structured financial dataset + schema validation gate
        df = generate_credit_risk_dataset(
            n_samples=self.config.data.n_samples,
            seed=self.config.seed,
            macro_drift_strength=self.config.data.macro_drift_strength,
        )
        validation = validate_dataframe(df)
        if not validation.passed:
            raise ValueError(f"Dataset validation failed: {validation.issues}")

        # 2. Leakage-safe temporal/stratified split & train-only preprocessing
        splits = prepare_dataset_splits(
            df=df,
            train_ratio=self.config.data.train_ratio,
            val_ratio=self.config.data.val_ratio,
            test_ratio=self.config.data.test_ratio,
            temporal_split=self.config.data.temporal_split,
            seed=self.config.seed,
        )

        # Compute out-of-time distribution drift once across numeric features
        drift_report = compute_feature_psi(
            reference_df=splits.train_df,
            current_df=splits.test_df,
            features=NUMERIC_FEATURES,
            drift_threshold=self.config.governance.max_feature_psi,
        )

        model_reports: list[ModelRunReport] = []
        fitted_models: dict[str, BaseFinancialModel] = {}
        threshold = self.config.governance.decision_threshold

        # 3. Train, optionally calibrate, evaluate, and audit each candidate model
        for spec in self.config.models:
            start_t = time.perf_counter()
            base_model = build_model(spec, seed=self.config.seed)
            base_model.fit(splits.X_train, splits.y_train, X_val=splits.X_val, y_val=splits.y_val)

            if spec.calibrate:
                model: BaseFinancialModel = CalibratedFinancialModel(
                    base_model=base_model,
                    method=spec.calibration_method,
                ).fit(splits.X_train, splits.y_train, X_val=splits.X_val, y_val=splits.y_val)
            else:
                model = base_model
            elapsed = round(time.perf_counter() - start_t, 3)

            val_probs = model.predict_proba(splits.X_val)
            test_probs = model.predict_proba(splits.X_test)

            val_metrics = compute_classification_metrics(splits.y_val, val_probs, threshold=threshold)
            test_metrics = compute_classification_metrics(
                splits.y_test, test_probs, threshold=threshold
            )

            importances = model.feature_importances(
                splits.feature_names,
                X_ref=splits.X_val,
                y_ref=splits.y_val,
            )
            top_importances = dict(list(importances.items())[:8])

            slices = evaluate_slices(
                df=splits.test_df,
                y_true=splits.y_test,
                y_prob=test_probs,
                slice_columns=["loan_purpose", "employment_status", *self.config.governance.protected_attributes],
                threshold=threshold,
            )

            fairness = evaluate_fairness(
                df=splits.test_df,
                y_true=splits.y_test,
                y_prob=test_probs,
                attribute=self.config.governance.fairness_attribute,
                threshold=threshold,
            )

            # Composable AI explanation faithfulness audit on deterministic test sample
            n_audit = min(self.config.governance.audit_explanation_samples, len(splits.X_test))
            faithfulness_passes = 0
            for idx in range(n_audit):
                local_drivers = model.local_feature_contributions(
                    splits.X_test[idx],
                    feature_names=splits.feature_names,
                    X_background=splits.X_train[:256],
                )
                explanation = generate_risk_explanation(
                    probability=float(test_probs[idx]),
                    top_drivers=local_drivers,
                    decision_threshold=threshold,
                    settings=self.settings,
                )
                audit = audit_explanation_faithfulness(
                    narrative=explanation.narrative,
                    expected_probability=float(test_probs[idx]),
                    expected_drivers=[name for name, _ in local_drivers[:3]],
                    decision_threshold=threshold,
                )
                if audit.passed:
                    faithfulness_passes += 1
            faithfulness_rate = faithfulness_passes / max(n_audit, 1)

            governance = run_governance_audit(
                metrics=test_metrics,
                fairness=fairness,
                drift=drift_report,
                explanation_faithfulness_rate=faithfulness_rate,
                thresholds=self.config.governance,
            )

            fitted_models[spec.name] = model
            model_reports.append(
                ModelRunReport(
                    model_name=spec.name,
                    model_type=model.model_type,
                    calibrated=spec.calibrate,
                    calibration_method=spec.calibration_method if spec.calibrate else None,
                    train_seconds=elapsed,
                    validation_metrics=val_metrics,
                    test_metrics=test_metrics,
                    top_feature_importances=top_importances,
                    slices=slices,
                    governance=governance,
                    metadata=model.metadata(),
                )
            )

        # 4. Select best governed model (prioritize PASS/REVIEW_REQUIRED, then ROC-AUC - ECE penalty)
        def _rank_key(report: ModelRunReport) -> tuple[int, float]:
            status_rank = {"PASS": 2, "REVIEW_REQUIRED": 1, "FAIL": 0}.get(
                report.governance.overall_status, 0
            )
            score = report.test_metrics.roc_auc - 0.5 * report.test_metrics.ece
            return (status_rank, score)

        best_report = max(model_reports, key=_rank_key)
        best_model = fitted_models[best_report.model_name]

        # 5. Persist model bundle, JSON report, CSV leaderboard, and Markdown summary
        bundle_path = run_dir / "best_model_bundle.joblib"
        joblib.dump(
            {
                "run_id": run_id,
                "model_name": best_report.model_name,
                "model_type": best_report.model_type,
                "decision_threshold": threshold,
                "preprocessor": splits.preprocessor,
                "feature_names": splits.feature_names,
                "model": best_model,
                "background_sample": splits.X_train[:256],
            },
            bundle_path,
        )
        # Also update latest pointer bundle for API / Streamlit zero-config serving
        latest_bundle_path = self.artifacts_dir / "latest_bundle.joblib"
        joblib.dump(joblib.load(bundle_path), latest_bundle_path)

        report_path = run_dir / "report.json"
        result = ExperimentResult(
            run_id=run_id,
            experiment_name=self.config.experiment_name,
            description=self.config.description,
            timestamp_utc=timestamp.isoformat(),
            seed=self.config.seed,
            data_validation=validation,
            split_sizes={
                "train": len(splits.train_df),
                "val": len(splits.val_df),
                "test": len(splits.test_df),
            },
            best_model_name=best_report.model_name,
            models=model_reports,
            report_path=str(report_path),
            bundle_path=str(bundle_path),
        )

        report_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        (self.artifacts_dir / "latest_report.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )

        leaderboard_df = pd.DataFrame(
            [
                {
                    "model_name": m.model_name,
                    "model_type": m.model_type,
                    "calibrated": m.calibrated,
                    "roc_auc": m.test_metrics.roc_auc,
                    "pr_auc": m.test_metrics.pr_auc,
                    "ks_statistic": m.test_metrics.ks_statistic,
                    "brier_score": m.test_metrics.brier_score,
                    "ece": m.test_metrics.ece,
                    "f1": m.test_metrics.f1,
                    "dp_diff": m.governance.fairness.demographic_parity_diff,
                    "di_ratio": m.governance.fairness.disparate_impact_ratio,
                    "max_psi": m.governance.drift.max_psi,
                    "faithfulness_rate": m.governance.explanation_faithfulness_rate,
                    "governance_status": m.governance.overall_status,
                }
                for m in model_reports
            ]
        )
        leaderboard_df.to_csv(run_dir / "leaderboard.csv", index=False)
        (run_dir / "summary.md").write_text(_render_markdown_summary(result), encoding="utf-8")

        self.registry.append(
            RunSummary(
                run_id=run_id,
                experiment_name=self.config.experiment_name,
                timestamp_utc=timestamp.isoformat(),
                best_model_name=best_report.model_name,
                best_model_type=best_report.model_type,
                best_roc_auc=best_report.test_metrics.roc_auc,
                best_ece=best_report.test_metrics.ece,
                best_ks=best_report.test_metrics.ks_statistic,
                governance_status=best_report.governance.overall_status,
                report_path=str(report_path),
            )
        )
        return result


def load_latest_report(artifacts_dir: str | Path = "artifacts") -> ExperimentResult | None:
    """Load the most recent ExperimentResult JSON if present."""
    latest = Path(artifacts_dir) / "latest_report.json"
    if not latest.exists():
        return None
    return ExperimentResult.model_validate(json.loads(latest.read_text(encoding="utf-8")))
