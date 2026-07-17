"""
Transforms a single raw booking record into the 33 PCA components the
deployed model was trained on, by replicating (not re-deriving) the exact
logic and fitted state from:

    notebooks/03c_Feature_Engineering.ipynb   (domain features, binning, encoding, scaling)
    notebooks/03e_Dimensionality_Reduction.ipynb  (scaling, PCA)

Cleaning rules from 03a (whitespace stripping, null imputation) are
deterministic/stateless and are re-implemented directly here — no fitted
object is needed for them. Everything else (OneHotEncoder, TargetEncoder,
StandardScaler x2, PCA, and the 54-feature selection list) is loaded from
the artifacts serialized by the notebooks' "Serialize Fitted Transformers"
cells, so this module cannot silently drift from what the model actually
saw during training.

Row-for-row numerical equivalence with the notebook pipeline is verified in
tests/test_raw_pipeline.py against a real held-out validation row.
"""

from pathlib import Path
from typing import Any

import joblib
import json
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "models" / "raw_pipeline_artifacts"

# --- Load fitted transformers + metadata once at import time ---
_ohe = joblib.load(ARTIFACTS_DIR / "fe_onehot_encoder.joblib")
_te = joblib.load(ARTIFACTS_DIR / "fe_target_encoder.joblib")
_fe_scaler = joblib.load(ARTIFACTS_DIR / "fe_standard_scaler.joblib")
with open(ARTIFACTS_DIR / "fe_metadata.json") as f:
    _fe_meta = json.load(f)

_dr_scaler = joblib.load(ARTIFACTS_DIR / "dr_standard_scaler.joblib")
_pca = joblib.load(ARTIFACTS_DIR / "dr_pca.joblib")
with open(ARTIFACTS_DIR / "dr_selected_feature_order.json") as f:
    _selected_feature_order: list[str] = json.load(f)

LEAKAGE_COLS = _fe_meta["leakage_cols"]
LOW_CARD_COLS = _fe_meta["low_cardinality_cols"]
HIGH_CARD_COLS = _fe_meta["high_cardinality_cols"]
COLUMNS_TO_SCALE = _fe_meta["columns_to_scale"]
LEADTIME_BINS = _fe_meta["leadtime_bins"]
LEADTIME_LABELS = _fe_meta["leadtime_labels"]
ADR_BINS = _fe_meta["adr_bins"]
ADR_LABELS = _fe_meta["adr_labels"]

# Raw fields expected on input: every H1/H2 column except the target and the
# two leakage columns dropped in 03c, plus HotelType (added in 03a from the
# H1/H2 source file, but here it's a genuine input since a single incoming
# booking isn't "from" either raw file).
RAW_INPUT_COLUMNS = [
    "HotelType", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "AssignedRoomType", "BookingChanges", "DepositType", "Agent", "Company",
    "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]


class RawPipelineError(ValueError):
    """Raised when a raw booking record can't be transformed (bad/missing fields)."""


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors 03a's cleaning rules (whitespace strip + null imputation only —
    the outlier-row-drop rules in 03a don't apply to a single incoming record
    you're trying to score, only to the offline training corpus)."""
    df = df.copy()

    object_cols = df.select_dtypes(include="object").columns.tolist()
    for col in object_cols:
        df[col] = df[col].astype(str).str.strip()

    df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0)
    df["Country"] = df["Country"].fillna("Unknown")
    df["Agent"] = pd.to_numeric(df["Agent"], errors="coerce").fillna(0)
    df["Company"] = pd.to_numeric(df["Company"], errors="coerce").fillna(0)

    return df


def _engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors 03c Step 1 exactly."""
    df = df.copy()
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["TotalPreviousBookings"] = df["PreviousCancellations"] + df["PreviousBookingsNotCanceled"]
    df["PastCancellationRate"] = df["PreviousCancellations"] / (df["TotalPreviousBookings"] + 1e-5)
    df["IsHighlyEngaged"] = (
        (df["TotalOfSpecialRequests"] > 0) | (df["RequiredCarParkingSpaces"] > 0)
    ).astype(int)
    return df


def _bin_continuous_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors 03c Step 3 exactly, using the training-derived bin edges."""
    df = df.copy()
    df["LeadTimeBin"] = pd.cut(df["LeadTime"], bins=LEADTIME_BINS, labels=LEADTIME_LABELS)
    df["ADRBin"] = pd.cut(df["ADR"], bins=ADR_BINS, labels=ADR_LABELS)
    return df


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors 03c Step 4, using the already-fitted OHE/TargetEncoder (transform only)."""
    ohe_out = pd.DataFrame(
        _ohe.transform(df[LOW_CARD_COLS]),
        columns=_ohe.get_feature_names_out(LOW_CARD_COLS),
        index=df.index,
    )
    te_out = _te.transform(df[HIGH_CARD_COLS])

    numeric = df.drop(columns=LOW_CARD_COLS + HIGH_CARD_COLS)
    return pd.concat([numeric, ohe_out, te_out], axis=1)


def _scale(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors 03c Step 5 (transform only, using the fitted scaler)."""
    df = df.copy()
    df[COLUMNS_TO_SCALE] = _fe_scaler.transform(df[COLUMNS_TO_SCALE])
    return df


def raw_booking_to_selected_features(raw: dict[str, Any]) -> pd.DataFrame:
    """
    Runs the raw booking through cleaning -> domain features -> binning ->
    encoding -> 03c scaling -> 03d's fixed 54-feature selection, and returns
    that 1-row DataFrame *before* the 03e PCA-stage scaler/PCA are applied.

    Split out from raw_booking_to_pca() so app/factor_analysis.py can run
    SHAP on the pre-PCA feature space and reuse the exact same encoding
    logic, rather than duplicating it.
    """
    missing = [c for c in RAW_INPUT_COLUMNS if c not in raw]
    if missing:
        raise RawPipelineError(f"Missing required raw fields: {missing}")

    df = pd.DataFrame([{col: raw[col] for col in RAW_INPUT_COLUMNS}])

    df = _clean(df)
    df = _engineer_domain_features(df)
    df = _bin_continuous_features(df)
    df = _encode(df)
    df = _scale(df)

    try:
        return df[_selected_feature_order]
    except KeyError as e:
        raise RawPipelineError(
            f"Encoded features don't match the model's expected 54-feature set "
            f"(likely an unseen category value). Detail: {e}"
        )


def raw_booking_to_pca(raw: dict[str, Any]) -> dict[str, float]:
    """
    Full pipeline: raw booking dict -> {PC_1: ..., ..., PC_33: ...}

    Replicates, in order: 03a cleaning -> 03c domain features -> 03c binning
    -> 03c encoding -> 03c scaling -> 03d feature selection (fixed list) ->
    03e scaling -> 03e PCA.
    """
    df_selected = raw_booking_to_selected_features(raw)
    scaled = _dr_scaler.transform(df_selected)
    pcs = _pca.transform(scaled)[0]

    return {f"PC_{i+1}": float(v) for i, v in enumerate(pcs)}
