import json

import pytest
from fastapi.testclient import TestClient

from carereturn.api import metrics
from carereturn.api.main import app
from tests.test_api import MODEL_NAME, MODEL_VERSION, VALID_PAYLOAD, client, model_dir

__all__ = ["client", "model_dir"]


def sample(name, **labels):
    return metrics.REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture()
def drift_file(tmp_path, monkeypatch):
    path = tmp_path / "drift_summary.json"
    monkeypatch.setenv("DRIFT_SUMMARY_PATH", str(path))
    return path


def test_prediction_volume_flagged_and_model_info(client):
    before = sample("carereturn_predictions_total")
    flagged_before = sample("carereturn_flagged_predictions_total")
    single = client.post("/predict", json=VALID_PAYLOAD).json()
    batch = client.post("/predict/batch", json={"encounters": [VALID_PAYLOAD] * 3}).json()

    flagged = single["flagged"] + sum(p["flagged"] for p in batch["predictions"])
    assert sample("carereturn_predictions_total") - before == 4
    assert sample("carereturn_flagged_predictions_total") - flagged_before == flagged
    assert (
        sample(
            "carereturn_model_info",
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            source="file",
        )
        == 1
    )


def test_requests_errors_and_bounded_labels(client):
    errors = {"endpoint": "/predict", "status_class": "4xx"}
    before = sample("carereturn_http_errors_total", **errors)
    client.post("/predict", json={})
    client.get("/random/path/123")
    body = client.get("/metrics")

    assert body.status_code == 200
    assert body.headers["content-type"].startswith("text/plain")
    assert sample("carereturn_http_errors_total", **errors) - before == 1
    assert 'endpoint="unmatched"' in body.text
    assert "/random/path" not in body.text
    assert 'endpoint="/metrics"' not in body.text
    assert "carereturn_http_request_duration_seconds_bucket" in body.text


def test_unhandled_error_is_counted(client, monkeypatch):
    labels = {"method": "POST", "endpoint": "/predict", "status": "500"}
    before = sample("carereturn_http_requests_total", **labels)

    def boom(frame):
        raise RuntimeError("boom")

    monkeypatch.setattr(app.state.model, "predict", boom)
    with pytest.raises(RuntimeError):
        client.post("/predict", json=VALID_PAYLOAD)
    assert sample("carereturn_http_requests_total", **labels) - before == 1


def test_drift_gauges_are_read_at_scrape_time(drift_file):
    api = TestClient(app)
    assert "carereturn_drift_summary_available 0.0" in api.get("/metrics").text

    drift_file.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-28T10:00:00Z",
                "drift_share": 0.4,
                "critical": True,
                "features": {"age": {"psi": 0.31, "drifted": True}},
            }
        )
    )
    text = api.get("/metrics").text
    assert "carereturn_drift_summary_available 1.0" in text
    assert "carereturn_drift_share 0.4" in text
    assert "carereturn_drift_critical 1.0" in text
    assert 'carereturn_drift_feature_psi{feature="age"} 0.31' in text
    assert 'carereturn_drift_feature_drifted{feature="age"} 1.0' in text


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[1, 2]",
        "[" * 100_000,
        '{"drift_share": "x", "critical": "yes", "generated_at": 3, "features": []}',
        '{"drift_share": NaN, "features": {"age": null, "bad name!": {"psi": 1}}}',
        '{"features": {"age": {"psi": 1' + "0" * 400 + "}}}",
    ],
    ids=["syntax", "not-object", "deep-nesting", "wrong-types", "nan", "huge-int"],
)
def test_corrupt_drift_file_does_not_break_scrape(drift_file, content):
    drift_file.write_text(content)
    response = TestClient(app).get("/metrics")
    assert response.status_code == 200
    assert "carereturn_predictions_total" in response.text
    assert "bad name" not in response.text


def test_drift_feature_cardinality_is_capped(drift_file):
    features = {f"f{i}": {"psi": 0.1, "drifted": False} for i in range(500)}
    drift_file.write_text(json.dumps({"features": features}))
    text = TestClient(app).get("/metrics").text
    assert text.count("carereturn_drift_feature_psi{") == metrics.MAX_DRIFT_FEATURES
