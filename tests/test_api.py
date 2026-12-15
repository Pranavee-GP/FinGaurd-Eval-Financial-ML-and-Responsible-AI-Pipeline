"""API integration tests for FastAPI governed scoring, experiment runner, and faithfulness endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from finguard.api.main import create_app
from finguard.config import (
    DataConfig,
    ExperimentConfig,
    GovernanceThresholds,
    ModelSpec,
    RuntimeSettings,
)
from finguard.pipelines import ExperimentRunner


def _seed_artifacts(artifacts_dir: Path) -> None:
    cfg = ExperimentConfig(
        experiment_name="api_fixture_run",
        seed=42,
        artifacts_dir=str(artifacts_dir),
        data=DataConfig(n_samples=450, temporal_split=True),
        models=[
            ModelSpec(
                name="lr_api",
                model_type="logistic_regression",
                calibrate=True,
                calibration_method="sigmoid",
            )
        ],
        governance=GovernanceThresholds(audit_explanation_samples=6),
    )
    ExperimentRunner(cfg).run()


def test_api_health_score_and_audit_flow(tmp_path: Path) -> None:
    _seed_artifacts(tmp_path)
    settings = RuntimeSettings(artifacts_dir=tmp_path, llm_provider="offline")
    client = TestClient(create_app(settings=settings))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    experiments = client.get("/api/v1/experiments")
    assert experiments.status_code == 200
    assert len(experiments.json()) == 1

    latest = client.get("/api/v1/experiments/latest")
    assert latest.status_code == 200
    assert latest.json()["best_model_name"] == "lr_api"

    score_resp = client.post(
        "/api/v1/score",
        json={
            "annual_income": 75000.0,
            "loan_amount": 32000.0,
            "debt_to_income": 0.48,
            "credit_score": 610,
            "credit_utilization": 0.68,
            "delinquencies_24m": 2,
            "inquiries_6m": 3,
            "account_age_months": 48,
            "savings_balance": 4000.0,
            "macro_rate_index": 5.1,
            "loan_purpose": "debt_consolidation",
            "employment_status": "contract",
        },
    )
    assert score_resp.status_code == 200
    payload = score_resp.json()
    assert 0.0 < payload["default_probability"] < 1.0
    assert payload["faithfulness_audit"]["passed"] is True

    audit_resp = client.post(
        "/api/v1/audit/explanation",
        json={
            "narrative": "Default probability is 2.0% (Risk Tier: LOW) based on region.",
            "expected_probability": 0.62,
            "expected_drivers": ["credit_score", "debt_to_income"],
            "decision_threshold": 0.35,
        },
    )
    assert audit_resp.status_code == 200
    assert audit_resp.json()["passed"] is False
    assert audit_resp.json()["no_prohibited_rationale"] is False
