"""Lightweight append-only JSONL experiment registry for reproducible ML tracking."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class RunSummary(BaseModel):
    """Compact queryable record stored in the experiment registry."""

    run_id: str
    experiment_name: str
    timestamp_utc: str
    best_model_name: str
    best_model_type: str
    best_roc_auc: float
    best_ece: float
    best_ks: float
    governance_status: str
    report_path: str


class ExperimentRegistry:
    """Stores and retrieves experiment run metadata in ``artifacts/registry.jsonl``."""

    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.registry_file = self.artifacts_dir / "registry.jsonl"

    def append(self, summary: RunSummary) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with self.registry_file.open("a", encoding="utf-8") as fh:
            fh.write(summary.model_dump_json() + "\n")

    def list_runs(self, limit: int = 20) -> list[RunSummary]:
        if not self.registry_file.exists():
            return []
        runs: list[RunSummary] = []
        with self.registry_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                runs.append(RunSummary.model_validate(json.loads(stripped)))
        runs.reverse()
        return runs[:limit]

    def latest(self) -> RunSummary | None:
        runs = self.list_runs(limit=1)
        return runs[0] if runs else None
