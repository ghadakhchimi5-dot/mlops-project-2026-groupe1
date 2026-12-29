"""Prometheus metrics of the serving API.

All label values come from bounded sets (route templates, known HTTP methods,
the served model, a capped list of drift features), never from raw request data.

Drift gauges are read at scrape time from the JSON file named by
`DRIFT_SUMMARY_PATH` (default `reports/drift_summary.json`). A missing or
corrupt file only sets `carereturn_drift_summary_available` to 0.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from carereturn import config

logger = logging.getLogger(__name__)

MAX_DRIFT_FEATURES = 64
MAX_DRIFT_FILE_BYTES = 1_000_000
_FEATURE_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
_KNOWN_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "carereturn_http_requests_total",
    "HTTP requests handled.",
    ["method", "endpoint", "status"],
    registry=REGISTRY,
)
ERRORS = Counter(
    "carereturn_http_errors_total",
    "HTTP requests answered with a 4xx or 5xx status.",
    ["endpoint", "status_class"],
    registry=REGISTRY,
)
LATENCY = Histogram(
    "carereturn_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)
PREDICTIONS = Counter(
    "carereturn_predictions_total", "Encounters scored (batch items count).", registry=REGISTRY
)
FLAGGED = Counter(
    "carereturn_flagged_predictions_total",
    "Encounters flagged as high risk.",
    registry=REGISTRY,
)
MODEL_INFO = Gauge(
    "carereturn_model_info",
    "Served model (value is always 1).",
    ["model_name", "model_version", "source"],
    registry=REGISTRY,
)


def observe_request(method: str, endpoint: str, status_code: int, seconds: float) -> None:
    """Record one handled request; `endpoint` must be a route template."""
    method = method if method in _KNOWN_METHODS else "OTHER"
    REQUESTS.labels(method, endpoint, str(status_code)).inc()
    LATENCY.labels(endpoint).observe(seconds)
    if status_code >= 400:
        ERRORS.labels(endpoint, f"{status_code // 100}xx").inc()


def observe_predictions(count: int, flagged: int) -> None:
    """Add scored and flagged encounters to the volume counters."""
    PREDICTIONS.inc(count)
    FLAGGED.inc(flagged)


def set_model_info(model_name: str, model_version: str, source: str) -> None:
    """Expose the served model, dropping any previously served one."""
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_name, model_version, source).set(1)


def drift_summary_path() -> Path:
    """Return the drift summary location (read from the environment on each call)."""
    return Path(os.environ.get("DRIFT_SUMMARY_PATH", config.REPORTS_DIR / "drift_summary.json"))


def _finite(value: Any) -> float | None:
    """Return `value` as a finite float, or None if it is not a number."""
    if not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _read_summary() -> dict[str, Any] | None:
    """Read the drift summary; None when absent, oversized or not a JSON object."""
    path = drift_summary_path()
    try:
        if not path.is_file() or path.stat().st_size > MAX_DRIFT_FILE_BYTES:
            return None
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        logger.warning("Unreadable drift summary %s: %s", path, exc)
        return None
    return summary if isinstance(summary, dict) else None


def _timestamp(value: Any) -> float | None:
    """Parse an ISO-8601 `generated_at` (naive values are taken as UTC)."""
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


class DriftCollector(Collector):
    """Turn the drift summary file into gauges at scrape time."""

    def collect(self) -> Iterator[GaugeMetricFamily]:
        """Yield availability, then every value present and valid in the file."""
        summary = _read_summary()
        yield GaugeMetricFamily(
            "carereturn_drift_summary_available",
            "1 if a readable drift summary was found.",
            value=0.0 if summary is None else 1.0,
        )
        if summary is None:
            return

        share = _finite(summary.get("drift_share"))
        if share is not None:
            yield GaugeMetricFamily(
                "carereturn_drift_share", "Share of drifted features.", value=share
            )
        if isinstance(summary.get("critical"), bool):
            yield GaugeMetricFamily(
                "carereturn_drift_critical",
                "1 if the global drift alert is critical.",
                value=float(summary["critical"]),
            )
        generated = _timestamp(summary.get("generated_at"))
        if generated is not None:
            yield GaugeMetricFamily(
                "carereturn_drift_generated_timestamp_seconds",
                "Unix time at which the drift summary was generated.",
                value=generated,
            )

        features = summary.get("features")
        if not isinstance(features, dict):
            return
        psi = GaugeMetricFamily(
            "carereturn_drift_feature_psi", "PSI per monitored feature.", labels=["feature"]
        )
        drifted = GaugeMetricFamily(
            "carereturn_drift_feature_drifted",
            "1 if the feature is declared drifted.",
            labels=["feature"],
        )
        valid = [
            (name, values)
            for name, values in features.items()
            if _FEATURE_NAME.fullmatch(name) and isinstance(values, dict)
        ]
        for name, values in valid[:MAX_DRIFT_FEATURES]:
            value = _finite(values.get("psi"))
            if value is not None:
                psi.add_metric([name], value)
            if isinstance(values.get("drifted"), bool):
                drifted.add_metric([name], float(values["drifted"]))
        yield psi
        yield drifted


REGISTRY.register(DriftCollector())


def render() -> bytes:
    """Serialise all metrics in the Prometheus text format."""
    return generate_latest(REGISTRY)
