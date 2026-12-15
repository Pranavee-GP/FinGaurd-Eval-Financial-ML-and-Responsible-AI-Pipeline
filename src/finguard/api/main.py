"""FastAPI application exposing governed credit scoring, experiment tracking, and narrative auditing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from finguard import __version__
from finguard.api.schemas import (
    ExplanationAuditRequest,
    FeatureDriver,
    HealthResponse,
    RunExperimentRequest,
    ScoreRequest,
    ScoreResponse,
)
from finguard.config import ExperimentConfig, RuntimeSettings, get_settings
from finguard.evaluation.faithfulness import (
    ExplanationAuditResult,
    audit_explanation_faithfulness,
    generate_risk_explanation,
    risk_tier_from_probability,
)
from finguard.pipelines.registry import ExperimentRegistry, RunSummary
from finguard.pipelines.runner import ExperimentResult, ExperimentRunner, load_latest_report


class _ModelBundleStore:
    """Lazy-loading handle for the latest trained & governed model bundle."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self._bundle: dict[str, Any] | None = None
        self._mtime: float = -1.0

    def load(self) -> dict[str, Any] | None:
        bundle_path = self.artifacts_dir / "latest_bundle.joblib"
        if not bundle_path.exists():
            return None
        mtime = bundle_path.stat().st_mtime
        if self._bundle is None or mtime != self._mtime:
            self._bundle = joblib.load(bundle_path)
            self._mtime = mtime
        return self._bundle


def create_app(settings: RuntimeSettings | None = None) -> FastAPI:
    """Create and configure the FinGuard Eval FastAPI application."""
    cfg = settings or get_settings()
    artifacts_dir = Path(cfg.artifacts_dir)
    bundle_store = _ModelBundleStore(artifacts_dir)
    registry = ExperimentRegistry(artifacts_dir)

    app = FastAPI(
        title="FinGuard Eval API",
        version=__version__,
        description=(
            "Governable Financial ML/DL Experimentation, Credit Risk Scoring, and "
            "Composable Responsible AI Explanation Auditing API."
        ),
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        bundle = bundle_store.load()
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=bundle is not None,
            active_model=bundle["model_name"] if bundle else None,
            llm_provider=cfg.llm_provider,
        )

    @app.get("/api/v1/experiments", response_model=list[RunSummary], tags=["experiments"])
    def list_experiments(limit: int = 20) -> list[RunSummary]:
        return registry.list_runs(limit=limit)

    @app.get("/api/v1/experiments/latest", response_model=ExperimentResult, tags=["experiments"])
    def get_latest_experiment() -> ExperimentResult:
        report = load_latest_report(artifacts_dir)
        if report is None:
            raise HTTPException(
                status_code=404,
                detail="No experiment report found yet. Trigger POST /api/v1/experiments/run first.",
            )
        return report

    @app.post("/api/v1/experiments/run", response_model=ExperimentResult, tags=["experiments"])
    def run_experiment(request: RunExperimentRequest) -> ExperimentResult:
        try:
            exp_config = ExperimentConfig.from_yaml(request.config_path)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        exp_config.artifacts_dir = str(artifacts_dir)
        runner = ExperimentRunner(config=exp_config, settings=cfg)
        result = runner.run()
        bundle_store.load()
        return result

    @app.post("/api/v1/score", response_model=ScoreResponse, tags=["inference"])
    def score_application(application: ScoreRequest) -> ScoreResponse:
        bundle = bundle_store.load()
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail="No trained model bundle available. Run an experiment first.",
            )

        row_df = pd.DataFrame([application.to_feature_dict()])
        X_row = bundle["preprocessor"].transform(row_df)
        model = bundle["model"]
        threshold = float(bundle["decision_threshold"])
        feature_names: list[str] = bundle["feature_names"]
        background = bundle.get("background_sample")

        prob = float(model.predict_proba(X_row)[0])
        tier = risk_tier_from_probability(prob, decision_threshold=threshold)
        decision = "MANUAL_REVIEW" if prob >= threshold else "APPROVE"

        local_drivers = model.local_feature_contributions(
            X_row[0],
            feature_names=feature_names,
            X_background=background,
        )
        top_drivers = local_drivers[:5]

        explanation = generate_risk_explanation(
            probability=prob,
            top_drivers=top_drivers,
            decision_threshold=threshold,
            settings=cfg,
        )
        audit = audit_explanation_faithfulness(
            narrative=explanation.narrative,
            expected_probability=prob,
            expected_drivers=[name for name, _ in top_drivers[:3]],
            decision_threshold=threshold,
        )

        return ScoreResponse(
            run_id=bundle["run_id"],
            model_name=bundle["model_name"],
            model_type=bundle["model_type"],
            default_probability=round(prob, 4),
            decision_threshold=threshold,
            risk_tier=tier,
            decision=decision,
            top_drivers=[
                FeatureDriver(feature=name, contribution=round(val, 5))
                for name, val in top_drivers
            ],
            explanation=explanation,
            faithfulness_audit=audit,
        )

    @app.post(
        "/api/v1/audit/explanation",
        response_model=ExplanationAuditResult,
        tags=["governance"],
    )
    def audit_explanation(request: ExplanationAuditRequest) -> ExplanationAuditResult:
        """Audit any LLM/agent-produced explanation against structured risk ground truth."""
        return audit_explanation_faithfulness(
            narrative=request.narrative,
            expected_probability=request.expected_probability,
            expected_drivers=request.expected_drivers,
            decision_threshold=request.decision_threshold,
        )

    return app


app = create_app()
