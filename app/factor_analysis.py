"""
Identifies which raw booking attributes most influenced a specific
cancellation prediction, to feed into the LLM-generated explanation
(app/llm_advisor.py).

METHOD (and its limitation, stated plainly):
The deployed model operates on 33 PCA components, not the original 54
selected features, so SHAP values computed directly on the model are only
interpretable in PC-space ("PC_7 pushed risk up") — not useful to a hotel
operator. To get human-readable attributions, this module:

  1. Runs SHAP's TreeExplainer on the model using the booking's 33 PCA
     components, getting one SHAP value per component for this instance.
  2. Maps those component-level attributions back to the original 54
     (scaled) features via the PCA transform's linearity: since
     PC_i = sum_j components_[i,j] * scaled_feature_j, an attribution
     redistribution of attribution_pc_i across features weighted by
     components_[i,j] is a standard, well-understood way to approximate
     feature-level attribution through a linear projection.

  This is an APPROXIMATION, not exact SHAP on the original features — the
  underlying tree model's nonlinear interactions between PCA components
  don't strictly decompose this way. It is, however, a reasonable and
  commonly-used way to get directionally-correct, ranked "what mattered
  most" output for a linear preprocessing step (PCA) ahead of a tree model.
  Treat the ranking as a helpful signal for the LLM narrative, not a
  certified causal attribution.
"""

from dataclasses import dataclass

import shap

from app.raw_pipeline import (
    HIGH_CARD_COLS,
    LOW_CARD_COLS,
    _dr_scaler,
    _pca,
    _selected_feature_order,
    raw_booking_to_selected_features,
)

# Friendly labels for engineered (non-passthrough, non-encoded) features.
ENGINEERED_LABELS = {
    "TotalGuests": "Total guests (adults + children + babies)",
    "PastCancellationRate": "Guest's historical cancellation rate",
    "IsHighlyEngaged": "Guest made special requests or reserved parking",
    "TotalPreviousBookings": "Guest's total previous bookings",
}

# Friendly labels for raw passthrough fields (used when no better label applies).
RAW_FIELD_LABELS = {
    "LeadTime": "Lead time (days before arrival)",
    "ArrivalDateYear": "Arrival year",
    "StaysInWeekendNights": "Weekend nights booked",
    "StaysInWeekNights": "Weeknights booked",
    "Adults": "Number of adults",
    "Children": "Number of children",
    "Babies": "Number of babies",
    "IsRepeatedGuest": "Repeated guest",
    "PreviousCancellations": "Previous cancellations by this guest",
    "PreviousBookingsNotCanceled": "Previous bookings honored by this guest",
    "BookingChanges": "Number of booking changes",
    "DaysInWaitingList": "Days on the waiting list",
    "ADR": "Average Daily Rate",
    "RequiredCarParkingSpaces": "Parking spaces requested",
    "TotalOfSpecialRequests": "Special requests made",
    "Agent": "Booking agent ID",
    "Company": "Booking company ID",
    "Country": "Guest's country",
}


@dataclass
class Factor:
    label: str
    contribution: float  # positive = increases cancellation risk


def _friendly_label(feature_name: str, raw_booking: dict) -> str:
    """Turns an encoded feature name + the original raw booking into a
    human-readable description, e.g. 'DepositType_Non Refund' + raw booking
    -> 'Deposit type: Non Refund'."""
    if feature_name in ENGINEERED_LABELS:
        return ENGINEERED_LABELS[feature_name]

    # One-hot encoded columns are named "{original_col}_{category}" by
    # sklearn's OneHotEncoder.get_feature_names_out().
    for col in LOW_CARD_COLS:
        prefix = f"{col}_"
        if feature_name.startswith(prefix):
            category = feature_name[len(prefix):]
            pretty_col = {
                "HotelType": "Hotel type",
                "DepositType": "Deposit type",
                "MarketSegment": "Market segment",
                "Meal": "Meal plan",
                "DistributionChannel": "Distribution channel",
                "CustomerType": "Customer type",
                "ReservedRoomType": "Reserved room type",
                "AssignedRoomType": "Assigned room type",
                "ArrivalDateMonth": "Arrival month",
                "LeadTimeBin": "Lead time category",
                "ADRBin": "Rate category",
            }.get(col, col)
            return f"{pretty_col}: {category}"

    if feature_name in HIGH_CARD_COLS:
        actual_value = raw_booking.get(feature_name, "unknown")
        return f"{RAW_FIELD_LABELS.get(feature_name, feature_name)}: {actual_value}"

    if feature_name in RAW_FIELD_LABELS:
        actual_value = raw_booking.get(feature_name, "unknown")
        return f"{RAW_FIELD_LABELS[feature_name]}: {actual_value}"

    return feature_name


def get_top_factors(model, raw_booking: dict, top_k: int = 5) -> dict[str, list[Factor]]:
    """
    Returns {"risk_factors": [...], "protective_factors": [...]}, each a
    list of up to top_k Factor objects, sorted by |contribution| descending.
    risk_factors push the prediction toward cancellation; protective_factors
    push it toward honoring the booking.
    """
    df_selected = raw_booking_to_selected_features(raw_booking)
    scaled = _dr_scaler.transform(df_selected)
    pcs = _pca.transform(scaled)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(pcs)

    # XGBoost binary classifiers via shap.TreeExplainer return a single
    # (n_samples, n_features) array of margin-space SHAP values for the
    # positive class in recent shap versions; handle the list-of-classes
    # form too for robustness across shap/xgboost version combinations.
    if isinstance(shap_values, list):
        shap_pcs = shap_values[-1][0]
    else:
        shap_pcs = shap_values[0]

    # Redistribute each PC's attribution across the 54 selected features via
    # the PCA loadings (see module docstring for the approximation this makes).
    raw_attribution = shap_pcs @ _pca.components_  # shape: (54,)

    factors = [
        Factor(label=_friendly_label(name, raw_booking), contribution=float(contrib))
        for name, contrib in zip(_selected_feature_order, raw_attribution)
    ]

    risk = sorted([f for f in factors if f.contribution > 0], key=lambda f: -f.contribution)[:top_k]
    protective = sorted([f for f in factors if f.contribution < 0], key=lambda f: f.contribution)[:top_k]

    return {"risk_factors": risk, "protective_factors": protective}
