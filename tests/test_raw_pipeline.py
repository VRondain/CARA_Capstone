"""
Proves app/raw_pipeline.py is numerically equivalent to the notebook chain
(03a -> 03c -> 03d -> 03e), not just structurally similar.

The reference fixtures were generated once from the actual, currently
re-validated pipeline run:
  - _raw_val_row0_reference.csv: row 0 of X_val BEFORE feature engineering
    (i.e. the raw booking fields), taken from the exact same
    train_test_split(test_size=0.2, random_state=42, stratify=y) used in
    03c, applied to hotel_bookings_cleaned.csv.
  - _val_reduced_pca_row0_reference.csv: row 0 of the notebook-produced
    val_reduced_pca.csv (same row, by position, since no shuffling happens
    between the split and the final PCA export).

If someone changes the pipeline notebooks (e.g. different bin edges, a new
domain feature) without updating app/raw_pipeline.py to match, this test
will fail — that's the point.
"""

from pathlib import Path

import pandas as pd
import pytest

from app.raw_pipeline import raw_booking_to_pca

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "models" / "raw_pipeline_artifacts"


@pytest.fixture(scope="module")
def raw_row():
    return pd.read_csv(FIXTURES_DIR / "_raw_val_row0_reference.csv").iloc[0].to_dict()


@pytest.fixture(scope="module")
def expected_pcs():
    df = pd.read_csv(FIXTURES_DIR / "_val_reduced_pca_row0_reference.csv")
    row = df.iloc[0]
    return {c: row[c] for c in df.columns if c != "IsCanceled"}


def test_raw_pipeline_matches_notebook_output_exactly(raw_row, expected_pcs):
    actual_pcs = raw_booking_to_pca(raw_row)

    assert set(actual_pcs.keys()) == set(expected_pcs.keys())
    for component, expected_value in expected_pcs.items():
        assert actual_pcs[component] == pytest.approx(expected_value, abs=1e-8), (
            f"{component} mismatch: got {actual_pcs[component]}, "
            f"expected {expected_value}"
        )


def test_raw_pipeline_rejects_missing_fields(raw_row):
    from app.raw_pipeline import RawPipelineError

    incomplete = dict(raw_row)
    del incomplete["LeadTime"]

    with pytest.raises(RawPipelineError):
        raw_booking_to_pca(incomplete)
