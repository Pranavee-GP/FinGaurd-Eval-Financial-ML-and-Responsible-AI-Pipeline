"""Command-line interface for running experiments, comparing runs, and serving the API."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from finguard.config import ExperimentConfig, get_settings
from finguard.pipelines.registry import ExperimentRegistry
from finguard.pipelines.runner import ExperimentRunner

app = typer.Typer(
    name="finguard",
    help="FinGuard Eval: Governable Financial ML/DL Experimentation & Responsible AI Evaluation CLI.",
)
console = Console()


@app.command("run")
def run_command(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to YAML experiment configuration.",
        ),
    ] = Path("configs/baseline_experiment.yaml"),
    artifacts_dir: Annotated[
        Path | None,
        typer.Option(
            "--artifacts-dir",
            help="Optional override for output artifacts directory.",
        ),
    ] = None,
) -> None:
    """Run a reproducible financial ML experiment and Responsible AI governance audit."""
    exp_cfg = ExperimentConfig.from_yaml(config)
    if artifacts_dir is not None:
        exp_cfg.artifacts_dir = str(artifacts_dir)

    console.print(f"[bold cyan]Running experiment:[/bold cyan] {exp_cfg.experiment_name} ({config})")
    result = ExperimentRunner(exp_cfg, settings=get_settings()).run()

    table = Table(title=f"Test Leaderboard — {result.run_id}")
    table.add_column("Model", style="bold")
    table.add_column("Type")
    table.add_column("ROC-AUC", justify="right")
    table.add_column("PR-AUC", justify="right")
    table.add_column("KS", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("Faithfulness", justify="right")
    table.add_column("Governance", justify="center")

    for m in result.models:
        tm = m.test_metrics
        gov = m.governance
        status_style = (
            "green"
            if gov.overall_status == "PASS"
            else ("yellow" if gov.overall_status == "REVIEW_REQUIRED" else "red")
        )
        table.add_row(
            m.model_name,
            m.model_type,
            f"{tm.roc_auc:.4f}",
            f"{tm.pr_auc:.4f}",
            f"{tm.ks_statistic:.4f}",
            f"{tm.brier_score:.4f}",
            f"{tm.ece:.4f}",
            f"{gov.explanation_faithfulness_rate:.0%}",
            f"[{status_style}]{gov.overall_status} ({gov.gates_passed}/{gov.gates_total})[/{status_style}]",
        )

    console.print(table)
    console.print(f"[bold green]Best Model:[/bold green] {result.best_model_name}")
    console.print(f"[bold]Report saved:[/bold] {result.report_path}")


@app.command("runs")
def list_runs_command(
    artifacts_dir: Annotated[Path, typer.Option("--artifacts-dir")] = Path("artifacts"),
    limit: Annotated[int, typer.Option("--limit", "-n")] = 10,
) -> None:
    """List recorded experiment runs from the local JSONL registry."""
    runs = ExperimentRegistry(artifacts_dir).list_runs(limit=limit)
    if not runs:
        console.print("[yellow]No experiment runs found yet. Execute `finguard run` first.[/yellow]")
        return

    table = Table(title="FinGuard Experiment Registry")
    table.add_column("Run ID", style="bold")
    table.add_column("Best Model")
    table.add_column("ROC-AUC", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("KS", justify="right")
    table.add_column("Governance")

    for run in runs:
        table.add_row(
            run.run_id,
            run.best_model_name,
            f"{run.best_roc_auc:.4f}",
            f"{run.best_ece:.4f}",
            f"{run.best_ks:.4f}",
            run.governance_status,
        )
    console.print(table)


@app.command("serve")
def serve_command(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
) -> None:
    """Launch the FastAPI governed scoring and auditing service."""
    uvicorn.run("finguard.api.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
