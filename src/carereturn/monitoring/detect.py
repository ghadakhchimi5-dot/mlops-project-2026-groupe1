"""Per-feature drift detection: PSI, KS / chi-square, Holm correction, effect size."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from carereturn import config

EPSILON = 1e-4
OTHER = "__other__"
MISSING = "missing"


def _as_category(series: pd.Series) -> pd.Series:
    """Normalize values to strings so that ``1`` and ``1.0`` are the same level."""
    if pd.api.types.is_numeric_dtype(series):
        series = series.astype("Float64").map(lambda v: f"{v:g}", na_action="ignore")
    return series.astype(object).where(series.notna(), MISSING).astype(str)


def categorical_counts(
    reference: pd.Series, current: pd.Series, rare_share: float
) -> tuple[np.ndarray, np.ndarray]:
    """Count both samples over shared levels, pooling levels rare in the reference."""
    ref, cur = _as_category(reference), _as_category(current)
    shares = ref.value_counts(normalize=True)
    kept = list(shares[shares >= rare_share].index)
    levels = [*kept, OTHER]
    counts = [
        s.where(s.isin(kept), OTHER).value_counts().reindex(levels, fill_value=0).to_numpy()
        for s in (ref, cur)
    ]
    used = (counts[0] + counts[1]) > 0
    return counts[0][used], counts[1][used]


def numeric_counts(
    reference: pd.Series, current: pd.Series, bins: int, rare_share: float
) -> tuple[np.ndarray, np.ndarray]:
    """Bin both samples on reference quantiles; few-valued counts stay discrete."""
    if reference.nunique() <= 2 * bins:
        return categorical_counts(reference, current, rare_share)
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))[1:-1]
    counts = []
    for series in (reference, current):
        index = np.searchsorted(edges, series.dropna().to_numpy(dtype=float), side="right")
        hist = np.bincount(index, minlength=len(edges) + 1)
        counts.append(np.append(hist, series.isna().sum()))
    used = (counts[0] + counts[1]) > 0
    return counts[0][used], counts[1][used]


def psi_from_counts(reference: np.ndarray, current: np.ndarray) -> float:
    """Compute the Population Stability Index between two aligned count vectors."""
    p = np.clip(reference / reference.sum(), EPSILON, None)
    q = np.clip(current / current.sum(), EPSILON, None)
    return float(np.sum((q - p) * np.log(q / p)))


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    settings: Mapping[str, Any],
    features: Sequence[str] | None = None,
    numeric_features: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Test every monitored feature of ``current`` against ``reference``.

    A feature drifts when ``PSI >= psi_alert``, or when its test stays
    significant after Holm correction *and* the effect size reaches
    ``min_effect``.

    Args:
        reference: Reference sample (training data).
        current: Batch to check.
        settings: ``detection`` section of ``monitoring.yaml``.
        features: Monitored columns (defaults to ``config.FEATURES``).
        numeric_features: Numeric subset (defaults to ``config.NUMERIC_FEATURES``).

    Returns:
        ``{"drift_share", "critical", "features": {name: {psi, drifted, test,
        p_adjusted, effect_size}}}``.

    """
    names = list(features or settings.get("features") or config.FEATURES)
    numeric = set(config.NUMERIC_FEATURES if numeric_features is None else numeric_features)
    rows: dict[str, dict[str, Any]] = {}
    p_values: list[float] = []
    for name in names:
        ref, cur = reference[name], current[name]
        if name in numeric:
            counts = numeric_counts(
                ref, cur, settings["numeric_bins"], settings["rare_category_share"]
            )
            result = ks_2samp(ref.dropna(), cur.dropna(), method="asymp")
            test, effect, p_value = "ks", float(result.statistic), float(result.pvalue)
        else:
            counts = categorical_counts(ref, cur, settings["rare_category_share"])
            test = "chi2"
            effect = float(
                0.5 * np.abs(counts[0] / counts[0].sum() - counts[1] / counts[1].sum()).sum()
            )
            p_value = (
                float(chi2_contingency(np.vstack(counts)).pvalue) if len(counts[0]) > 1 else 1.0
            )
        rows[name] = {"psi": psi_from_counts(*counts), "test": test, "effect_size": effect}
        p_values.append(p_value)

    for name, p_adjusted in zip(names, holm_adjust(p_values), strict=True):
        row = rows[name]
        row["p_adjusted"] = float(p_adjusted)
        row["drifted"] = bool(
            row["psi"] >= settings["psi_alert"]
            or (p_adjusted < settings["alpha"] and row["effect_size"] >= settings["min_effect"])
        )
    share = sum(row["drifted"] for row in rows.values()) / len(rows)
    return {
        "drift_share": float(share),
        "critical": bool(share >= settings["critical_share"]),
        "features": rows,
    }
