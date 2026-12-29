"""Quality gates and champion comparison deciding whether a candidate is promoted.

``run_training`` always moves the ``champion`` alias of the model name it is
given. The flow therefore trains under ``<name>-candidate`` in a staging
directory; only a candidate passing :func:`evaluate_gates` is copied to the
production registry name and to the deployed artifact paths. The deployed
champion is never touched by a rejected candidate.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from sklearn.metrics import average_precision_score

from carereturn import config
from carereturn.models.tracking import make_client

LOGGER = logging.getLogger(__name__)


def champion_average_precision(
    *, val_file: Path, model_file: Path, meta_file: Path, tracking_uri: str, model_name: str
) -> tuple[float | None, str]:
    """Score the deployed champion on the current validation split.

    The deployed artifact files take precedence; the registry alias is used
    when there are none.

    Returns:
        ``(ap, status)`` with status ``"scored"``, ``"none"`` (no champion yet)
        or ``"incomparable"`` (a champion exists but cannot score this data).

    """
    features: list[str] = list(config.FEATURES)
    try:
        if model_file.is_file():
            model = joblib.load(model_file)
            if meta_file.is_file():
                features = json.loads(meta_file.read_text(encoding="utf-8"))["features"]
        else:
            mlflow.set_tracking_uri(tracking_uri)
            try:
                make_client(tracking_uri).get_model_version_by_alias(model_name, "champion")
            except MlflowException:
                return None, "none"
            model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
        frame = pd.read_parquet(val_file)
        scores = model.predict_proba(frame[features])[:, 1]
    except Exception as exc:  # noqa: BLE001 - any failure means "cannot compare"
        LOGGER.warning("Deployed champion cannot be scored: %r", exc)
        return None, "incomparable"
    return float(average_precision_score(frame[config.TARGET].astype(int), scores)), "scored"


def evaluate_gates(
    val_metrics: Mapping[str, float],
    test_metrics: Mapping[str, float],
    champion_ap: float | None,
    champion_status: str,
    thresholds: Mapping[str, float],
    registered: bool = True,
) -> dict[str, Any]:
    """Apply the absolute quality gates and the comparison with the champion.

    Returns:
        ``{"promote": bool, "checks": {name: bool}, "champion_ap", "champion_status"}``.

    """
    checks = {
        "beats_dummy": bool(registered),
        "val_ap_lift": val_metrics["average_precision"]
        >= thresholds["min_ap_lift"] * val_metrics["prevalence"],
        "val_recall_at_k": val_metrics["recall_at_k"] >= thresholds["min_recall_at_k"],
        "test_ap_lift": test_metrics["average_precision"]
        >= thresholds["min_test_ap_lift"] * test_metrics["prevalence"],
        "not_worse_than_champion": champion_status == "none"
        or (
            champion_status == "scored"
            and val_metrics["average_precision"] >= champion_ap + thresholds["min_ap_gain"]
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "promote": all(checks.values()),
        "checks": checks,
        "champion_ap": champion_ap,
        "champion_status": champion_status,
    }


def _patch_json(source: Path, destination: Path, changes: Mapping[str, Any]) -> None:
    content = json.loads(source.read_text(encoding="utf-8"))
    content.update(changes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def promote(
    *,
    staging: Path,
    candidate_version: str,
    candidate_name: str,
    model_name: str,
    tracking_uri: str,
    models_dir: Path,
    reports_dir: Path,
) -> str:
    """Copy the candidate to the production registry name and deployed paths.

    Returns:
        The new production model version.

    """
    client = make_client(tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    source = client.get_model_version(candidate_name, candidate_version)
    version = str(mlflow.register_model(f"runs:/{source.run_id}/model", model_name).version)
    identity = {"model_name": model_name, "model_version": version}
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(staging / "models" / "model.joblib", models_dir / "model.joblib")
    _patch_json(staging / "models" / "model_meta.json", models_dir / "model_meta.json", identity)
    reports_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(staging / "reports" / "val_metrics.json", reports_dir / "val_metrics.json")
    _patch_json(
        staging / "reports" / "test_metrics.json", reports_dir / "test_metrics.json", identity
    )
    shutil.copytree(staging / "reports" / "figures", reports_dir / "figures", dirs_exist_ok=True)
    client.set_registered_model_alias(model_name, "champion", version)
    LOGGER.info("Promoted %s version %s to champion", model_name, version)
    return version
