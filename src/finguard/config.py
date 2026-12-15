"""Application settings and YAML experiment configuration contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RuntimeSettings(BaseSettings):
    """Runtime environment settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="FINGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    log_level: str = "INFO"
    artifacts_dir: Path = Path("artifacts")
    default_config: Path = Path("configs/baseline_experiment.yaml")
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Optional composable LLM adapter (defaults to offline deterministic explainer)
    llm_provider: Literal["offline", "openai_compatible"] = "offline"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 15.0


class DataConfig(BaseModel):
    """Dataset generation and temporal split settings."""

    n_samples: int = Field(default=4500, ge=300, le=200_000)
    temporal_split: bool = True
    train_ratio: float = Field(default=0.65, gt=0.4, lt=0.85)
    val_ratio: float = Field(default=0.15, gt=0.05, lt=0.4)
    test_ratio: float = Field(default=0.20, gt=0.05, lt=0.4)
    macro_drift_strength: float = Field(default=0.18, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_split_ratios(self) -> DataConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")
        return self


class ModelSpec(BaseModel):
    """Configuration for a single model run inside an experiment."""

    name: str = Field(min_length=1)
    model_type: Literal["logistic_regression", "hist_gradient_boosting", "tabular_mlp"]
    calibrate: bool = True
    calibration_method: Literal["sigmoid", "isotonic", "temperature"] = "sigmoid"
    params: dict[str, Any] = Field(default_factory=dict)


class GovernanceThresholds(BaseModel):
    """Regulated financial model risk management (SR 11-7 inspired) gates."""

    decision_threshold: float = Field(default=0.35, gt=0.0, lt=1.0)
    min_roc_auc: float = Field(default=0.72, ge=0.5, le=1.0)
    max_ece: float = Field(default=0.08, gt=0.0, le=0.5)
    max_demographic_parity_diff: float = Field(default=0.20, gt=0.0, le=1.0)
    max_equal_opportunity_diff: float = Field(default=0.20, gt=0.0, le=1.0)
    min_disparate_impact_ratio: float = Field(default=0.70, gt=0.0, le=1.0)
    max_feature_psi: float = Field(default=0.25, gt=0.0, le=2.0)
    fairness_attribute: str = "age_band"
    protected_attributes: list[str] = Field(default_factory=lambda: ["age_band", "region"])
    audit_explanation_samples: int = Field(default=25, ge=5, le=500)


class ExperimentConfig(BaseModel):
    """Top-level reproducible experiment configuration."""

    experiment_name: str = Field(min_length=1)
    description: str = ""
    seed: int = 42
    artifacts_dir: str = "artifacts"
    data: DataConfig = Field(default_factory=DataConfig)
    models: list[ModelSpec] = Field(min_length=1)
    governance: GovernanceThresholds = Field(default_factory=GovernanceThresholds)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise TypeError(f"Experiment config at {config_path} must be a YAML mapping.")
        return cls.model_validate(raw)


def get_settings() -> RuntimeSettings:
    """Return runtime environment settings."""
    return RuntimeSettings()
