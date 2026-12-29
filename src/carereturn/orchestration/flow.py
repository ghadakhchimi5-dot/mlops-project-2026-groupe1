"""Prefect 3 flows: training pipeline and human-approved retraining.

Local run: ``python -m carereturn.orchestration.flow [--output-dir DIR]``.
With ``--output-dir`` every output, including the MLflow database, goes to DIR
and the project's ``models/`` and ``reports/`` are left untouched.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.flow_runs import pause_flow_run
from prefect.input import RunInput

from carereturn import config
from carereturn.data.io import (
    read_code_mappings,
    read_parquet,
    read_raw,
    write_json_report,
    write_parquet,
)
from carereturn.data.prepare import prepare_cohort
from carereturn.data.split import assert_no_patient_overlap, group_split, split_summary
from carereturn.data.validate import validate_dataframe
from carereturn.models.evaluate import run_evaluation
from carereturn.models.train import run_training
from carereturn.monitoring import load_settings
from carereturn.orchestration.ingest import ensure_raw
from carereturn.orchestration.promotion import champion_average_precision, evaluate_gates, promote


@dataclass(frozen=True)
class Workspace:
    """Where one pipeline run reads and writes."""

    raw_dir: Path
    cohort_file: Path
    splits: dict[str, Path]
    models_dir: Path
    reports_dir: Path
    tracking_uri: str
    experiment: str
    model_name: str


def make_workspace(output_dir: str | None = None, raw_dir: str | None = None) -> Workspace:
    """Project paths by default; everything under ``output_dir`` when given."""
    root = Path(output_dir).resolve() if output_dir else None
    processed = root / "data" / "processed" if root else config.PROCESSED_DIR
    return Workspace(
        raw_dir=Path(raw_dir) if raw_dir else config.RAW_DIR,
        cohort_file=root / "data" / "interim" / "cohort.parquet" if root else config.COHORT_FILE,
        splits={name: processed / path.name for name, path in config.SPLIT_FILES.items()},
        models_dir=root / "models" if root else config.MODELS_DIR,
        reports_dir=root / "reports" if root else config.REPORTS_DIR,
        tracking_uri=f"sqlite:///{root / 'mlflow.db'}" if root else config.MLFLOW_TRACKING_URI,
        experiment=config.MLFLOW_EXPERIMENT,
        model_name=config.REGISTERED_MODEL_NAME,
    )


@task(retries=3, retry_delay_seconds=[10, 30, 60], cache_policy=NO_CACHE)
def ingest(workspace: Workspace) -> dict[str, str]:
    """Fetch the raw files if needed and verify their checksums."""
    return ensure_raw(workspace.raw_dir)


@task(retries=1, retry_delay_seconds=5, cache_policy=NO_CACHE)
def validate(workspace: Workspace) -> None:
    """Fail the run when the raw data breaks the schema contract."""
    report = validate_dataframe(
        read_raw(workspace.raw_dir / config.RAW_DATA_FILE.name),
        read_code_mappings(workspace.raw_dir / config.RAW_MAPPING_FILE.name),
    )
    write_json_report(report, workspace.reports_dir / config.DATA_VALIDATION_FILE.name)
    if not report["passed"]:
        raise ValueError(f"Data validation failed: {report['checks']}")


@task(retries=1, retry_delay_seconds=5, cache_policy=NO_CACHE)
def prepare(workspace: Workspace) -> None:
    """Build the analysis cohort."""
    raw = read_raw(workspace.raw_dir / config.RAW_DATA_FILE.name)
    write_parquet(prepare_cohort(raw), workspace.cohort_file)


@task(retries=1, retry_delay_seconds=5, cache_policy=NO_CACHE)
def split(workspace: Workspace) -> None:
    """Split by patient with the seed and proportions of params.yaml."""
    params = config.load_params()
    fractions = {name: float(value) for name, value in params["split"].items()}
    splits = group_split(read_parquet(workspace.cohort_file), int(params["seed"]), fractions)
    for name, path in workspace.splits.items():
        write_parquet(splits[name], path)
    write_json_report(
        split_summary(splits, int(params["seed"]), fractions, assert_no_patient_overlap(splits)),
        workspace.reports_dir / config.SPLIT_SUMMARY_FILE.name,
    )


@task(retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def train(workspace: Workspace, staging: Path) -> dict[str, Any]:
    """Train under the candidate registry name, into the staging directory."""
    return run_training(
        train_file=workspace.splits["train"],
        val_file=workspace.splits["val"],
        model_file=staging / "models" / "model.joblib",
        meta_file=staging / "models" / "model_meta.json",
        val_metrics_file=staging / "reports" / "val_metrics.json",
        figures_dir=staging / "reports" / "figures",
        tracking_uri=workspace.tracking_uri,
        experiment_name=workspace.experiment,
        registered_model_name=f"{workspace.model_name}-candidate",
    )


@task(retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def evaluate(workspace: Workspace, staging: Path) -> dict[str, Any]:
    """Score the candidate once on the test split."""
    return run_evaluation(
        test_file=workspace.splits["test"],
        model_file=staging / "models" / "model.joblib",
        meta_file=staging / "models" / "model_meta.json",
        test_metrics_file=staging / "reports" / "test_metrics.json",
        figures_dir=staging / "reports" / "figures",
        tracking_uri=workspace.tracking_uri,
        experiment_name=workspace.experiment,
    )


@task(retries=1, retry_delay_seconds=10, cache_policy=NO_CACHE)
def register(
    workspace: Workspace, staging: Path, training: dict[str, Any], test_report: dict[str, Any]
) -> dict[str, Any]:
    """Promote the candidate only if it passes the gates against the champion."""
    champion_ap, status = champion_average_precision(
        val_file=workspace.splits["val"],
        model_file=workspace.models_dir / "model.joblib",
        meta_file=workspace.models_dir / "model_meta.json",
        tracking_uri=workspace.tracking_uri,
        model_name=workspace.model_name,
    )
    val_report = json.loads((staging / "reports" / "val_metrics.json").read_text(encoding="utf-8"))
    decision = evaluate_gates(
        val_report["selected_at_threshold"],
        test_report["metrics"],
        champion_ap,
        status,
        load_settings()["promotion"],
        registered=training["registered"],
    )
    decision["candidate_version"] = training["model_version"]
    decision["model_version"] = None
    if decision["promote"]:
        decision["model_version"] = promote(
            staging=staging,
            candidate_version=training["model_version"],
            candidate_name=f"{workspace.model_name}-candidate",
            model_name=workspace.model_name,
            tracking_uri=workspace.tracking_uri,
            models_dir=workspace.models_dir,
            reports_dir=workspace.reports_dir,
        )
    else:
        get_run_logger().warning("Candidate rejected, champion unchanged: %s", decision["checks"])
    write_json_report(decision, workspace.reports_dir / "promotion_decision.json")
    return decision


@flow(name="carereturn-training", log_prints=True)
def training_flow(output_dir: str | None = None, raw_dir: str | None = None) -> dict[str, Any]:
    """Ingest, validate, prepare, split, train, evaluate and register."""
    workspace = make_workspace(output_dir, raw_dir)
    ingest(workspace)
    validate(workspace)
    prepare(workspace)
    split(workspace)
    with tempfile.TemporaryDirectory(prefix="carereturn-staging-") as temporary:
        staging = Path(temporary)
        training = train(workspace, staging)
        test_report = evaluate(workspace, staging)
        return register(workspace, staging, training, test_report)


class RetrainingApproval(RunInput):
    """Human answer to the retraining request."""

    approve: bool = False
    approver: str = ""


@flow(name="carereturn-retraining", log_prints=True)
def retraining_flow(
    reason: str = "drift alert", output_dir: str | None = None, timeout_seconds: int = 86400
) -> dict[str, Any]:
    """Pause until a named person approves, then run the training flow.

    There is no parameter that skips the approval. Resume the paused run from
    the Prefect UI. Without an answer the run fails and nothing is trained.
    """
    logger = get_run_logger()
    summary_file = make_workspace(output_dir).reports_dir / "drift_summary.json"
    drift = "no drift summary available"
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        drift = f"drift_share={summary['drift_share']:.2f}, critical={summary['critical']}"
    logger.info("Retraining requested (%s; %s). Waiting for human approval.", reason, drift)
    answer = pause_flow_run(wait_for_input=RetrainingApproval, timeout=timeout_seconds)
    if answer is None or not answer.approve or not answer.approver.strip():
        logger.warning("Retraining not approved; nothing was changed.")
        return {"approved": False}
    logger.info("Retraining approved by %s", answer.approver)
    return {"approved": True, "decision": training_flow(output_dir=output_dir)}


def main(argv: list[str] | None = None) -> None:
    """Run the training flow once."""
    parser = argparse.ArgumentParser(description="Run the CareReturn training flow")
    parser.add_argument("--output-dir", help="redirect all outputs and MLflow here")
    parser.add_argument("--raw-dir", help="directory holding the raw UCI files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(training_flow(output_dir=args.output_dir, raw_dir=args.raw_dir), indent=2))


if __name__ == "__main__":
    main()
