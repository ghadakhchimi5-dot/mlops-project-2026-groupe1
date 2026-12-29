"""Tests for carereturn.data.prepare: exclusions, target mapping, columns."""

from __future__ import annotations

import pandas as pd
import pytest

from carereturn.config import EXCLUDED_DISCHARGE_CODES, FEATURES, ID_COLUMNS, TARGET, TARGET_SOURCE
from carereturn.data.prepare import add_patient_history, prepare_cohort


def test_prepare_excludes_death_and_hospice(raw_df):
    cohort = prepare_cohort(raw_df)
    excluded_mask = raw_df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_CODES)
    assert 11 in EXCLUDED_DISCHARGE_CODES and 13 in EXCLUDED_DISCHARGE_CODES
    assert len(cohort) == int((~excluded_mask).sum())
    assert not cohort["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_CODES).any()


def test_prepare_target_mapping(raw_df):
    cohort = prepare_cohort(raw_df)
    expected = (raw_df[TARGET_SOURCE] == "<30").astype(int)
    expected = expected.loc[~raw_df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_CODES)]
    expected = expected.reset_index(drop=True)
    assert cohort[TARGET].tolist() == expected.tolist()
    assert set(cohort[TARGET].unique()) <= {0, 1}
    assert pd.api.types.is_integer_dtype(cohort[TARGET])


def test_prepare_keeps_only_ids_features_target(cohort_df):
    assert list(cohort_df.columns) == ID_COLUMNS + FEATURES + [TARGET]


def test_prepare_positive_rows_match_readmitted_lt30(cohort_df):
    assert (cohort_df[TARGET] == 1).sum() > 0
    assert (cohort_df[TARGET] == 0).sum() > 0


def test_prepare_raises_on_missing_columns():
    frame = pd.DataFrame({"encounter_id": [1], "readmitted": ["NO"]})
    with pytest.raises(ValueError, match="missing required column"):
        prepare_cohort(frame)


def test_history_uses_only_earlier_stays_and_no_labels():
    frame = pd.DataFrame(
        {
            "patient_nbr": [1, 1, 2, 1],
            "encounter_id": [30, 10, 5, 20],
            "admission_type_id": [3, 1, 1, 1],
            "time_in_hospital": [9, 2, 7, 4],
            "num_medications": [5, 6, 7, 8],
            "number_diagnoses": [1, 2, 3, 4],
            "discharge_disposition_id": [1, 3, 1, 6],
            "diag_1": ["428", "486", "250", "715"],
            "readmitted": ["NO", "<30", "NO", ">30"],
        }
    )
    out = add_patient_history(frame)
    assert out["encounter_id"].tolist() == [30, 10, 5, 20]  # row order preserved
    assert out["prior_encounters"].tolist() == [2, 0, 0, 1]
    assert out["prev_diag_1"].fillna("-").tolist() == ["715", "-", "-", "486"]
    assert out["prior_mean_time_in_hospital"].iloc[0] == 3.0
    assert out["prior_emergency_admissions"].tolist() == [2, 0, 0, 1]
    pd.testing.assert_frame_equal(
        out.drop(columns="readmitted"),
        add_patient_history(frame.assign(readmitted="NO")).drop(columns="readmitted"),
    )
