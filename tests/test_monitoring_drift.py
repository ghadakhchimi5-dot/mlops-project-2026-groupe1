import json

import numpy as np
import pytest

from carereturn import config
from carereturn.monitoring import load_settings
from carereturn.monitoring.detect import detect_drift, holm_adjust, psi_from_counts
from carereturn.monitoring.simulate import age_flag, make_batch, raking_weights, run_simulation
from tests.test_models_fixtures import build_dataset, write_splits


@pytest.fixture()
def settings():
    content = load_settings()
    content["simulation"].update(batch_size=1500, calibration_replicates=3)
    return content


def test_psi_and_holm():
    same = np.array([50, 50])
    assert psi_from_counts(same, same) == 0
    assert psi_from_counts(same, np.array([90, 10])) > 0.2
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_raking_reaches_both_targets():
    rng = np.random.default_rng(0)
    a, b = rng.random(2000) < 0.4, rng.random(2000) < 0.5
    weights = raking_weights([a, b], [0.8, 0.9])
    assert weights[a].sum() == pytest.approx(0.8)
    assert weights[b].sum() == pytest.approx(0.9)


def test_batch_is_seeded_and_keeps_complete_rows(settings):
    pool = build_dataset(600, seed=1)
    spec = {"age_share": 0.9, "emergency_share": 0.7}
    first = make_batch(pool, spec, settings["simulation"], 5)
    assert first.equals(make_batch(pool, spec, settings["simulation"], 5))
    assert age_flag(first["age"], 70).mean() > 0.85
    assert set(first["encounter_id"]) <= set(pool["encounter_id"])


def test_identical_data_has_no_drift(settings):
    frame = build_dataset(800, seed=2)
    result = detect_drift(frame, frame, settings["detection"])
    assert result["drift_share"] == 0 and result["critical"] is False


def test_critical_when_many_features_shift(settings):
    frame = build_dataset(800, seed=2)
    shifted = frame.copy()
    for column in config.NUMERIC_FEATURES:
        shifted[column] = shifted[column] * 3 + 5
    monitored = [*config.NUMERIC_FEATURES, "age"]
    result = detect_drift(frame, shifted, settings["detection"], features=monitored)
    assert result["critical"] is True
    assert all(result["features"][c]["drifted"] for c in config.NUMERIC_FEATURES)


def test_simulation_outputs(tmp_path, settings):
    splits = write_splits(build_dataset(6000, seed=3), tmp_path / "data")
    report = run_simulation(
        train_file=splits["train"],
        val_file=splits["val"],
        reports_dir=tmp_path,
        settings=settings,
    )
    assert not any(r["drifted"] for r in report["batches"]["control"]["features"].values())
    assert report["batches"]["shift_strong"]["features"]["age"]["drifted"]
    summary = json.loads((tmp_path / "drift_summary.json").read_text())
    assert set(summary) == {"generated_at", "drift_share", "critical", "features"}
    assert set(summary["features"]) == set(settings["detection"]["features"])
    assert all(set(row) == {"psi", "drifted"} for row in summary["features"].values())
    assert (tmp_path / "drift_report.html").stat().st_size > 1000


def test_unknown_batch_is_rejected(tmp_path, settings):
    with pytest.raises(ValueError, match="Unknown batch"):
        run_simulation(reports_dir=tmp_path, settings=settings, summary_batch="nope")
