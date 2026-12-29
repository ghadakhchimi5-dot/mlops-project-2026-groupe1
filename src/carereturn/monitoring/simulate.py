"""Simulate production batches with data drift, detect it and write the reports.

Usage: ``python -m carereturn.monitoring.simulate [--batch NAME] [--output-dir DIR]``.

This is a SIMULATION: the dataset offers no reliable time ordering, so batches
are resampled from validation. It exercises *data* drift only; without labelled
outcomes nothing can be concluded about concept drift.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from carereturn import config
from carereturn.monitoring import load_settings
from carereturn.monitoring.detect import detect_drift

LOGGER = logging.getLogger(__name__)

NOTE = (
    "Simulated data drift (resampled validation rows), not a historical evolution. "
    "Input drift does not demonstrate concept drift."
)


def age_flag(age: pd.Series, threshold: float) -> np.ndarray:
    """Flag rows whose age (number or ``[70-80)`` band) starts at ``threshold`` or more."""

    def lower_bound(value: Any) -> float:
        match = re.search(r"\d+", str(value))
        return float(match.group()) if match else np.nan

    return age.map(lower_bound).to_numpy(dtype=float) >= threshold


def emergency_flag(admission_type: pd.Series, code: int) -> np.ndarray:
    """Flag emergency admissions (stored as int, float or string codes)."""
    return (pd.to_numeric(admission_type, errors="coerce") == code).to_numpy()


def raking_weights(
    flags: list[np.ndarray], targets: list[float], iterations: int = 100
) -> np.ndarray:
    """Row weights giving each boolean flag its target share (iterative proportional fitting).

    Raking changes only the two marginals and keeps the association between
    them, so rows stay internally coherent.

    Raises:
        ValueError: If a flag is constant, so its share cannot be changed.

    """
    weights = np.full(len(flags[0]), 1.0 / len(flags[0]))
    for flag in flags:
        if flag.all() or not flag.any():
            raise ValueError("Cannot shift a share: the validation data holds a single group")
    for _ in range(iterations):
        for flag, target in zip(flags, targets, strict=True):
            current = weights[flag].sum()
            weights = np.where(
                flag, weights * target / current, weights * (1 - target) / (1 - current)
            )
    return weights / weights.sum()


def make_batch(
    pool: pd.DataFrame, spec: Mapping[str, Any], settings: Mapping[str, Any], seed: int
) -> pd.DataFrame:
    """Resample complete rows of ``pool`` according to one batch specification."""
    flags, targets = [], []
    if "age_share" in spec:
        flags.append(age_flag(pool["age"], settings["age_threshold"]))
        targets.append(spec["age_share"])
    if "emergency_share" in spec:
        flags.append(emergency_flag(pool["admission_type_id"], settings["emergency_code"]))
        targets.append(spec["emergency_share"])
    weights = raking_weights(flags, targets) if flags else None
    rng = np.random.default_rng(seed)
    index = rng.choice(len(pool), size=settings["batch_size"], replace=True, p=weights)
    return pool.iloc[index].reset_index(drop=True)


def _shares(frame: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, float]:
    shares = {}
    if "age" in frame:
        shares["age_share"] = float(age_flag(frame["age"], settings["age_threshold"]).mean())
    if "admission_type_id" in frame:
        flag = emergency_flag(frame["admission_type_id"], settings["emergency_code"])
        shares["emergency_share"] = float(flag.mean())
    return shares


def write_evidently_report(
    reference: pd.DataFrame, current: pd.DataFrame, path: Path, settings: Mapping[str, Any]
) -> Path:
    """Write the Evidently HTML dashboard (PSI per feature) for one batch."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    monitored = list(settings.get("features") or config.FEATURES)
    numeric = [c for c in config.NUMERIC_FEATURES if c in monitored]
    categorical = [c for c in monitored if c not in numeric]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=categorical)

    def dataset(frame: pd.DataFrame) -> Dataset:
        data = frame[monitored].copy()
        for column in categorical:
            data[column] = data[column].astype(object).where(data[column].notna(), "missing")
            data[column] = data[column].astype(str)
        return Dataset.from_pandas(data, data_definition=definition)

    preset = DataDriftPreset(
        method="psi",
        threshold=settings["psi_alert"],
        drift_share=settings["critical_share"],
    )
    snapshot = Report([preset], metadata={"note": NOTE}).run(dataset(current), dataset(reference))
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    return path


def _write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)  # atomic: the metrics exporter may be reading it


def run_simulation(
    *,
    train_file: Path = config.SPLIT_FILES["train"],
    val_file: Path = config.SPLIT_FILES["val"],
    reports_dir: Path = config.REPORTS_DIR,
    settings: Mapping[str, Any] | None = None,
    summary_batch: str | None = None,
    html: bool = True,
) -> dict[str, Any]:
    """Generate every batch, detect drift and write the reports.

    Writes ``drift_summary.json`` (selected batch, fixed schema),
    ``drift_simulation.json`` (seed, parameters, all batches, control noise
    floor) and ``drift_report.html`` (Evidently, selected batch).

    Returns:
        The content of ``drift_simulation.json``.

    Raises:
        ValueError: If the selected batch name is unknown.

    """
    settings = settings or load_settings()
    simulation, detection, seed = settings["simulation"], settings["detection"], settings["seed"]
    specs = {spec["name"]: spec for spec in simulation["batches"]}
    selected = summary_batch or simulation["summary_batch"]
    if selected not in specs:
        raise ValueError(f"Unknown batch '{selected}'; choose from {sorted(specs)}")

    reference = pd.read_parquet(train_file)
    pool = pd.read_parquet(val_file)
    batches, results = {}, {}
    for offset, (name, spec) in enumerate(specs.items()):
        batches[name] = make_batch(pool, spec, simulation, seed + offset)
        results[name] = {
            "seed": seed + offset,
            "targets": {k: v for k, v in spec.items() if k != "name"},
            "observed": _shares(batches[name], simulation),
            **detect_drift(reference, batches[name], detection),
        }
        LOGGER.info(
            "Batch %s: drift_share=%.3f critical=%s drifted=%s",
            name,
            results[name]["drift_share"],
            results[name]["critical"],
            [f for f, row in results[name]["features"].items() if row["drifted"]],
        )

    replicates = [
        detect_drift(reference, make_batch(pool, {}, simulation, seed + 1000 + i), detection)[
            "features"
        ]
        for i in range(simulation["calibration_replicates"])
    ]
    noise = [row for replicate in replicates for row in replicate.values()]
    calibration = {
        "replicates": len(replicates),
        "max_psi": max((row["psi"] for row in noise), default=None),
        "max_effect_size": max((row["effect_size"] for row in noise), default=None),
        "false_alerts": sum(row["drifted"] for row in noise),
    }

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    report = {
        "generated_at": generated_at,
        "note": NOTE,
        "settings": {"seed": seed, "simulation": simulation, "detection": detection},
        "reference_rows": len(reference),
        "reference_shares": _shares(reference, simulation),
        "summary_batch": selected,
        "control_calibration": calibration,
        "batches": results,
    }
    chosen = results[selected]
    summary = {
        "generated_at": generated_at,
        "drift_share": chosen["drift_share"],
        "critical": chosen["critical"],
        "features": {
            name: {"psi": row["psi"], "drifted": row["drifted"]}
            for name, row in chosen["features"].items()
        },
    }
    if html:
        write_evidently_report(
            reference, batches[selected], reports_dir / "drift_report.html", detection
        )
    _write_json(report, reports_dir / "drift_simulation.json")
    _write_json(summary, reports_dir / "drift_summary.json")
    return report


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=NOTE)
    parser.add_argument("--batch", help="batch written to drift_summary.json and the HTML report")
    parser.add_argument("--output-dir", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run_simulation(reports_dir=args.output_dir, summary_batch=args.batch)
    LOGGER.info("Drift reports written to %s. %s", args.output_dir, NOTE)


if __name__ == "__main__":
    main()
