"""Integration tests for the YAML-configured ExperimentRunner and JSONL registry."""

from __future__ import annotations

from pathlib import Path

from finguard.config import DataConfig, ExperimentConfig, GovernanceThresholds, ModelSpec
from finguard.pipelines import ExperimentRegistry, ExperimentRunner


def test_experiment_runner_executes_and_persists_artifacts(tmp_path: Path) -> None:
    config = ExperimentConfig(
        experiment_name="pytest_smoke_experiment",
        seed=42,
        artifacts_dir=str(tmp_path),
        data=DataConfig(n_samples=500, temporal_split=True),
        models=[
            ModelSpec(
                name="lr_test",
                model_type="logistic_regression",
                calibrate=True,
                calibration_method="sigmoid",
            ),
            ModelSpec(
                name="mlp_test",
                model_type="tabular_mlp",
                calibrate=True,
                calibration_method="temperature",
                params={"hidden_dims": [16, 8], "epochs": 6, "batch_size": 64},
            ),
        ],
        governance=GovernanceThresholds(audit_explanation_samples=8),
    )

    result = ExperimentRunner(config).run()
    assert len(result.models) == 2
    assert Path(result.report_path).exists()
    assert Path(result.bundle_path).exists()
    assert (tmp_path / "latest_report.json").exists()
    assert (tmp_path / "latest_bundle.joblib").exists()

    runs = ExperimentRegistry(tmp_path).list_runs()
    assert len(runs) == 1
    assert runs[0].run_id == result.run_id
