import mlflow
import mlflow.sklearn
import pytest
from fastapi.testclient import TestClient

from carereturn import config
from carereturn.api.main import app
from carereturn.api.model_loader import (
    ModelLoader,
    ModelNotFoundError,
    RegistryModelLoader,
    loader_from_env,
)
from tests.test_api import VALID_PAYLOAD, make_pipeline, make_synthetic_frame, make_targets

NAME = config.REGISTERED_MODEL_NAME


@pytest.fixture()
def registry(tmp_path):
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient(uri, registry_uri=uri)
    experiment = client.create_experiment("t", artifact_location=(tmp_path / "art").as_uri())
    frame = make_synthetic_frame()
    with mlflow.start_run(experiment_id=experiment):
        mlflow.log_param("threshold", 0.42)
        mlflow.sklearn.log_model(
            make_pipeline().fit(frame, make_targets(frame)), "model", registered_model_name=NAME
        )
    client.set_registered_model_alias(NAME, "champion", "1")
    yield uri
    mlflow.set_tracking_uri(previous)


def test_file_is_the_default_source(monkeypatch):
    monkeypatch.delenv("MODEL_SOURCE", raising=False)
    assert isinstance(loader_from_env(), ModelLoader)


def test_unknown_source_is_rejected(monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "s3")
    with pytest.raises(ModelNotFoundError):
        loader_from_env()


def test_champion_is_served_with_run_threshold(registry, monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "registry")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    with TestClient(app) as api:
        body = api.post("/predict", json=VALID_PAYLOAD).json()
        scrape = api.get("/metrics").text
    assert body["threshold"] == pytest.approx(0.42)
    assert body["model_version"] == "1"
    assert body["model_name"] == NAME
    assert 'source="registry"' in scrape


def test_missing_alias_raises(registry):
    with pytest.raises(ModelNotFoundError):
        RegistryModelLoader(registry, alias="nobody").load()


def test_unknown_source_leaves_api_unavailable(monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "s3")
    with TestClient(app) as api:
        assert api.get("/health").status_code == 503
