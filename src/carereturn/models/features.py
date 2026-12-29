"""Preprocessing and pipeline builders for the readmission risk model.

All preprocessing lives inside a single :class:`sklearn.pipeline.Pipeline` so
that imputation, encoding and scaling are fit on the training split only.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from carereturn import config


class AsStringTransformer(BaseEstimator, TransformerMixin):
    """Coerce every column to string while keeping missing values as NaN.

    The source data mixes categorical columns stored as integers
    (``admission_type_id`` and friends) with real string columns. Casting to
    string makes both share one encoding path. Missing values are restored
    afterwards so that the downstream :class:`~sklearn.impute.SimpleImputer`
    imputes them (the literal ``"None"`` used for lab results is a genuine
    category and is preserved as-is).
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> AsStringTransformer:  # noqa: N803, ARG002
        """No-op fit, kept for scikit-learn API compatibility.

        Args:
            X: Input frame (unused, the transform is stateless).
            y: Optional target (ignored).

        Returns:
            The fitted transformer.

        """
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Cast columns to string and keep originally missing cells as NaN.

        Numeric columns (integer administrative codes possibly holding NaN,
        hence stored as floats) are normalized through a nullable Int64 so
        that ``1`` and ``1.0`` always encode to the same category ``"1"``.

        Args:
            X: DataFrame or array-like holding the categorical columns.

        Returns:
            Object array of string values with NaN preserved for missing cells.

        """
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        missing = frame.isna()
        out = frame.copy()
        for column in out.columns:
            series = out[column]
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                with contextlib.suppress(TypeError, ValueError):
                    out[column] = series.astype("Int64")
        return out.astype(str).mask(missing, np.nan).to_numpy(dtype=object)

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return the output feature names (identity mapping).

        Args:
            input_features: Names of the input columns.

        Returns:
            Array of the input column names.

        """
        if input_features is None:
            raise ValueError("input_features is required for AsStringTransformer")
        return np.asarray(input_features, dtype=object)


def icd9_family(code: Any) -> str:
    """Map an ICD-9 code to a clinical family (grouping of Strack et al., 2014).

    Args:
        code: Raw diagnosis code such as ``"428"``, ``"250.83"`` or ``"V57"``.

    Returns:
        The family name, or ``"missing"`` for absent or ``"?"`` codes.

    """
    if pd.isna(code) or str(code).strip() in ("", "?"):
        return "missing"
    text = str(code).strip().upper()
    if text.startswith(("V", "E")):
        return "supplementary"
    try:
        number = int(float(text))
    except ValueError:
        return "other"
    if number == 250:
        return "diabetes"
    ranges = {
        "circulatory": ((390, 459), (785, 785)),
        "respiratory": ((460, 519), (786, 786)),
        "digestive": ((520, 579), (787, 787)),
        "genitourinary": ((580, 629), (788, 788)),
        "injury": ((800, 999),),
        "musculoskeletal": ((710, 739),),
        "neoplasms": ((140, 239),),
        "mental": ((290, 319),),
    }
    for family, bounds in ranges.items():
        if any(low <= number <= high for low, high in bounds):
            return family
    return "other"


class _ColumnDeriver(TransformerMixin, BaseEstimator):
    """Base class of the stateless feature derivations."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> _ColumnDeriver:  # noqa: N803, ARG002
        """No-op fit (the transform is stateless)."""
        self.n_features_in_ = X.shape[1]
        return self


class Icd9Grouper(_ColumnDeriver):
    """Replace each diagnosis code column by its ICD-9 family."""

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return an object array of families, one column per diagnosis."""
        return np.column_stack([X[column].map(icd9_family) for column in X.columns])

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return one ``<column>_family`` name per input column."""
        return np.asarray([f"{name}_family" for name in input_features], dtype=object)


class MedicationCounts(_ColumnDeriver):
    """Count prescribed and dose-changed diabetes medications."""

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return ``[n_active, n_changed]``; NaN when no optional drug is reported."""
        active = X.isin(["Steady", "Up", "Down"]).sum(axis=1)
        changed = X.isin(["Up", "Down"]).sum(axis=1)
        counts = np.column_stack([active, changed]).astype(float)
        # Insulin alone (legacy requests) would understate the counts.
        optional = [column for column in X.columns if column != "insulin"]
        counts[X[optional].isna().all(axis=1).to_numpy()] = np.nan
        return counts

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return the two count names."""
        return np.asarray(["n_meds_active", "n_meds_changed"], dtype=object)


class PriorVisitTotal(_ColumnDeriver):
    """Total visits (outpatient, emergency, inpatient) in the year before the stay."""

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return the row-wise sum as a single column."""
        return X.sum(axis=1, min_count=1).to_numpy(dtype=float).reshape(-1, 1)

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return the total name."""
        return np.asarray(["prior_visits_total"], dtype=object)


class HistoryNumbers(_ColumnDeriver):
    """Numeric view of the patient history, plus "same diagnosis family as before"."""

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return the history columns as floats (NaN when unknown)."""
        numbers = [name for name in config.HISTORY_FEATURES if name != "prev_diag_1"]
        values = X[numbers].apply(pd.to_numeric).to_numpy(dtype=float)
        previous = X["prev_diag_1"].map(icd9_family)
        same = (X["diag_1"].map(icd9_family) == previous).astype(float)
        same[previous == "missing"] = np.nan
        return np.column_stack([values, same])

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return the numeric history names."""
        numbers = [name for name in config.HISTORY_FEATURES if name != "prev_diag_1"]
        return np.asarray([*numbers, "prev_same_diag_family"], dtype=object)


class CodeStrings(_ColumnDeriver):
    """Normalise codes to strings (3-digit ICD-9 category) before target encoding."""

    def transform(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Return an object array of code strings, ``"missing"`` when absent."""

        def normalise(value: Any) -> str:
            if pd.isna(value) or value == "?":
                return "missing"
            return str(value).split(".")[0]

        return np.column_stack([X[column].map(normalise) for column in X.columns])

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        """Return one ``<column>_code`` name per input column."""
        return np.asarray([f"{name}_code" for name in input_features], dtype=object)


def build_preprocessor(
    *,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    cat_min_frequency: float = 0.01,
) -> ColumnTransformer:
    """Build the preprocessing column transformer.

    Numeric features are median-imputed then standardized. Categorical
    features are cast to string, constant-imputed with the token ``"missing"``
    and one-hot encoded. Categories seen less than ``cat_min_frequency``
    (proportion of rows) are grouped into a single infrequent bucket, and
    unseen categories at predict time are encoded as all-zeros. Diagnosis codes
    are grouped into ICD-9 families, and medication and prior-visit totals are
    derived; all of these use only information known at discharge.

    Args:
        numeric_features: Numeric column names (defaults to
            :data:`carereturn.config.NUMERIC_FEATURES`).
        categorical_features: Categorical column names (defaults to
            :data:`carereturn.config.CATEGORICAL_FEATURES`).
        cat_min_frequency: Minimum category frequency; rarer levels are
            grouped together.

    Returns:
        A fitted-on-demand (not yet fitted) :class:`ColumnTransformer`.

    """
    numeric = list(numeric_features or config.NUMERIC_FEATURES)
    categorical = list(categorical_features or config.CATEGORICAL_FEATURES)
    diagnoses = [name for name in categorical if name in config.DIAG_FEATURES]
    categorical = [name for name in categorical if name not in diagnoses]
    medications = [name for name in categorical if name in config.MEDICATION_FEATURES]

    numeric_pipeline: Pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline: Pipeline = Pipeline(
        steps=[
            ("to_str", AsStringTransformer()),
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    min_frequency=cat_min_frequency,
                ),
            ),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical),
    ]
    if diagnoses:
        encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, min_frequency=cat_min_frequency
        )
        diagnosis_pipeline = Pipeline([("group", Icd9Grouper()), ("onehot", encoder)])
        transformers.append(("diag", diagnosis_pipeline, diagnoses))
    if medications:
        transformers.append(
            (
                "meds",
                Pipeline([("count", MedicationCounts()), *clone(numeric_pipeline).steps]),
                ["insulin", *medications],
            )
        )
    if set(config.PRIOR_VISIT_FEATURES) <= set(numeric):
        transformers.append(
            (
                "prior",
                Pipeline([("total", PriorVisitTotal()), *clone(numeric_pipeline).steps]),
                list(config.PRIOR_VISIT_FEATURES),
            )
        )
    if diagnoses:
        history = Pipeline(
            [
                ("numbers", HistoryNumbers()),
                # -1 keeps "no earlier stay / unknown" distinct from real values.
                ("imputer", SimpleImputer(strategy="constant", fill_value=-1)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("history", history, [*config.HISTORY_FEATURES, "diag_1"]))
        # Cross-fitted within the fitting data, so a row never encodes its own label.
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        codes = Pipeline(
            [("str", CodeStrings()), ("target", TargetEncoder(target_type="binary", cv=folds))]
        )
        transformers.append(("codes", codes, list(config.TARGET_ENCODED_FEATURES)))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(
    estimator: Any,
    *,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    cat_min_frequency: float = 0.01,
) -> Pipeline:
    """Wrap preprocessing and an estimator into one scikit-learn pipeline.

    Args:
        estimator: Unfitted classifier implementing the scikit-learn API.
        numeric_features: Numeric column names (defaults to config).
        categorical_features: Categorical column names (defaults to config).
        cat_min_frequency: Minimum category frequency for the one-hot encoder.

    Returns:
        A :class:`sklearn.pipeline.Pipeline` with steps
        ``("preprocess", "clf")``, to be fit on the training split only.

    """
    return Pipeline(
        steps=[
            (
                "preprocess",
                build_preprocessor(
                    numeric_features=numeric_features,
                    categorical_features=categorical_features,
                    cat_min_frequency=cat_min_frequency,
                ),
            ),
            ("clf", estimator),
        ]
    )
