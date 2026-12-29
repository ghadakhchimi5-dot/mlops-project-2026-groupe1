import json
from types import SimpleNamespace

import joblib
import pytest
from mlflow.tracking import MlflowClient
from prefect.testing.utilities import prefect_test_harness

from carereturn import config
from carereturn.models.train import run_training
from carereturn.orchestration import flow, ingest, promotion
from tests.test_models_fixtures import build_dataset, write_splits

GOOD = {"average_precision": 0.30, "prevalence": 0.11, "recall_at_k": 0.40}
LIMITS = {
    "min_ap_lift": 1.5,
    "min_recall_at_k": 0.3,
    "min_test_ap_lift": 1.3,
    "min_ap_gain": 0.0,
}


@pytest.mark.parametrize(
    ("champion_ap", "status", "promote"),
    [
        (None, "none", True),
        (0.29, "scored", True),
        (0.31, "scored", False),
        (None, "incomparable", False),
    ],
)
def test_champion_comparison(champion_ap, status, promote):
    decision = promotion.evaluate_gates(GOOD, GOOD, champion_ap, status, LIMITS)
    assert decision["promote"] is promote


def test_quality_gates_block_weak_candidate():
    weak = {**GOOD, "average_precision": 0.12}
    assert not promotion.evaluate_gates(weak, GOOD, None, "none", LIMITS)["promote"]
    assert not promotion.evaluate_gates(GOOD, GOOD, None, "none", LIMITS, False)["promote"]


def test_checksum_mismatch_is_rejected(tmp_path):
    for name in ingest.RAW_FILES:
        (tmp_path / name).write_text("tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ingest.ensure_raw(tmp_path)


def _train(root, splits, name, uri):
    return run_training(
        train_file=splits["train"],
        val_file=splits["val"],
        model_file=root / "models" / "model.joblib",
        meta_file=root / "models" / "model_meta.json",
        val_metrics_file=root / "reports" / "val_metrics.json",
        figures_dir=root / "reports" / "figures",
        tracking_uri=uri,
        experiment_name="flow-tests",
        registered_model_name=name,
        params={
            "seed": 1,
            "train": {"budget_fraction": 0.2, "models": {"logreg": {"max_iter": 500}}},
        },
    )


def test_promotion_moves_alias_and_artifacts(tmp_path):
    splits = write_splits(build_dataset(600, seed=4), tmp_path / "data")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    staging = tmp_path / "staging"
    champion = _train(tmp_path / "prod", splits, "model", uri)
    candidate = _train(staging, splits, "model-candidate", uri)
    for name in ("test_metrics.json",):
        (staging / "reports" / name).write_text(json.dumps({"metrics": GOOD}))
    client = MlflowClient(tracking_uri=uri)
    alias = lambda: str(client.get_model_version_by_alias("model", "champion").version)  # noqa: E731
    assert alias() == champion["model_version"]  # candidate training left it alone

    ap, status = promotion.champion_average_precision(
        val_file=splits["val"],
        model_file=tmp_path / "prod" / "models" / "model.joblib",
        meta_file=tmp_path / "prod" / "models" / "model_meta.json",
        tracking_uri=uri,
        model_name="model",
    )
    assert status == "scored" and 0 < ap <= 1

    version = promotion.promote(
        staging=staging,
        candidate_version=candidate["model_version"],
        candidate_name="model-candidate",
        model_name="model",
        tracking_uri=uri,
        models_dir=tmp_path / "prod" / "models",
        reports_dir=tmp_path / "prod" / "reports",
    )
    assert alias() == version != champion["model_version"]
    meta = json.loads((tmp_path / "prod" / "models" / "model_meta.json").read_text())
    assert (meta["model_name"], meta["model_version"]) == ("model", version)
    assert meta["features"] == config.FEATURES
    assert joblib.load(tmp_path / "prod" / "models" / "model.joblib") is not None


@pytest.fixture(scope="module")
def prefect_backend():
    with prefect_test_harness():
        yield


@pytest.mark.parametrize(
    "answer",
    [
        None,
        SimpleNamespace(approve=False, approver="a"),
        SimpleNamespace(approve=True, approver=" "),
    ],
)
def test_retraining_needs_explicit_approval(monkeypatch, tmp_path, prefect_backend, answer):
    monkeypatch.setattr(flow, "pause_flow_run", lambda **_: answer)
    monkeypatch.setattr(flow, "training_flow", lambda **_: pytest.fail("trained unapproved"))
    assert flow.retraining_flow(output_dir=str(tmp_path)) == {"approved": False}


def test_retraining_runs_once_approved(monkeypatch, tmp_path, prefect_backend):
    answer = SimpleNamespace(approve=True, approver="reviewer")
    monkeypatch.setattr(flow, "pause_flow_run", lambda **_: answer)
    monkeypatch.setattr(flow, "training_flow", lambda **_: {"promote": False})
    assert flow.retraining_flow(output_dir=str(tmp_path))["approved"] is True
