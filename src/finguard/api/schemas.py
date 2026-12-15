"""Pydantic request and response schemas for the FinGuard Eval REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from finguard.data.schemas import CreditApplication
from finguard.evaluation.faithfulness import ExplanationAuditResult, RiskExplanation


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    active_model: str | None = None
    llm_provider: str


class FeatureDriver(BaseModel):
    feature: str
    contribution: float


class ScoreResponse(BaseModel):
    run_id: str
    model_name: str
    model_type: str
    default_probability: float
    decision_threshold: float
    risk_tier: str
    decision: str
    top_drivers: list[FeatureDriver]
    explanation: RiskExplanation
    faithfulness_audit: ExplanationAuditResult


class ExplanationAuditRequest(BaseModel):
    narrative: str = Field(..., min_length=5)
    expected_probability: float = Field(..., ge=0.0, le=1.0)
    expected_drivers: list[str] = Field(default_factory=list)
    decision_threshold: float = Field(default=0.35, gt=0.0, lt=1.0)


class RunExperimentRequest(BaseModel):
    config_path: str = "configs/baseline_experiment.yaml"


class ScoreRequest(CreditApplication):
    """Alias inheriting full CreditApplication validation contract."""
