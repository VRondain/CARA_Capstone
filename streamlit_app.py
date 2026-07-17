"""
Streamlit UI for CARA (Cancellation Analysis for Reservations &
Accommodations) — a Docker-free way to run the deployment locally. Reuses
the exact same model artifact and raw-feature pipeline as the FastAPI app
(app/model_loader.py, app/raw_pipeline.py), so predictions from either
interface are guaranteed identical.

Run with:
    streamlit run streamlit_app.py

See DEPLOYMENT.md for details.
"""

import base64
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.factor_analysis import get_top_factors  # noqa: E402
from app.llm_advisor import PROVIDER_MODELS, LLMError, build_prompt, generate_explanation  # noqa: E402
from app.model_loader import bundle, N_FEATURES_EXPECTED  # noqa: E402
from app.raw_pipeline import RawPipelineError, raw_booking_to_pca  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
ICON_PATH = REPO_ROOT / "assets" / "cara_icon.png"
_icon = Image.open(ICON_PATH) if ICON_PATH.exists() else "🏨"

st.set_page_config(
    page_title="CARA - Cancellation Analysis for Reservations & Accommodations",
    page_icon=_icon,
    layout="wide",
)


@st.cache_resource
def load_model_bundle():
    bundle.load()
    return bundle


try:
    loaded_bundle = load_model_bundle()
    model_load_error = None
except FileNotFoundError as e:
    loaded_bundle = None
    model_load_error = str(e)


# ---------------------------------------------------------------------------
# Sidebar — LLM configuration (session-only; never written to disk)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("LLM Configuration")
    st.caption(
        "Used to generate the plain-English explanation and recommendations "
        "below each prediction. Kept only in this browser session — not "
        "saved to disk, and cleared when you close or restart the app."
    )

    llm_provider = st.selectbox("LLM Provider", options=list(PROVIDER_MODELS.keys()), key="llm_provider")

    show_key = st.checkbox("Show API key", value=False, key="show_api_key")
    llm_api_key = st.text_input(
        "API Key",
        type="default" if show_key else "password",
        key="llm_api_key",
    )

    llm_model = st.selectbox("Model", options=PROVIDER_MODELS[llm_provider], key="llm_model")

    llm_configured = bool(llm_api_key)
    if not llm_configured:
        st.info("Enter an API key to enable AI-generated explanations.")


if loaded_bundle is None:
    st.error("Model failed to load")
    st.caption(model_load_error)
    st.stop()

def _b64_icon() -> str:
    if not ICON_PATH.exists():
        return ""
    return base64.b64encode(ICON_PATH.read_bytes()).decode("utf-8")


_icon_b64 = _b64_icon()
icon_html = (
    f'<img src="data:image/png;base64,{_icon_b64}" width="64" style="border-radius:14px;" />'
    if _icon_b64
    else ""
)

st.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:16px; margin-bottom:0.25rem;">
        {icon_html}
        <div style="display:flex; align-items:baseline; gap:14px; flex-wrap:wrap;">
            <span style="font-size:2.25rem; font-weight:700; color:#1B2A4A; line-height:1;">CARA</span>
            <span style="font-size:1.05rem; color:#5A6B80;">Cancellation Analysis for Reservations &amp; Accommodations</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Predicts the probability a hotel booking will be canceled.")


def render_explanation(raw_booking: dict, proba: float):
    prediction_label = "Likely to CANCEL" if proba >= 0.5 else "Likely to be HONORED"
    color = "inverse" if proba >= 0.5 else "normal"

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Cancellation probability", f"{proba:.1%}", delta=prediction_label, delta_color=color)
    with col2:
        st.progress(min(max(proba, 0.0), 1.0))

    with st.spinner("Analyzing contributing factors..."):
        try:
            factors = get_top_factors(loaded_bundle.model, raw_booking, top_k=5)
        except Exception as e:
            st.warning(f"Couldn't compute contributing factors: {e}")
            factors = {"risk_factors": [], "protective_factors": []}

    st.subheader("What's driving this prediction?")

    if st.session_state.get("llm_api_key"):
        prompt = build_prompt(raw_booking, proba, factors["risk_factors"], factors["protective_factors"])
        with st.spinner(f"Asking {st.session_state['llm_provider']}..."):
            try:
                explanation = generate_explanation(
                    provider=st.session_state["llm_provider"],
                    api_key=st.session_state["llm_api_key"],
                    model=st.session_state["llm_model"],
                    prompt=prompt,
                )
                st.markdown(explanation)
            except LLMError as e:
                st.error(f"Couldn't generate an AI explanation: {e}")
                _render_raw_factors(factors)
    else:
        st.info("Configure an LLM provider and API key in the sidebar for an AI-generated explanation and retention recommendations.")
        _render_raw_factors(factors)


def _render_raw_factors(factors: dict):
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Factors increasing risk**")
        if factors["risk_factors"]:
            for f in factors["risk_factors"]:
                st.markdown(f"- {f.label}")
        else:
            st.caption("None identified")
    with col_b:
        st.markdown("**Factors decreasing risk**")
        if factors["protective_factors"]:
            for f in factors["protective_factors"]:
                st.markdown(f"- {f.label}")
        else:
            st.caption("None identified")


# ---------------------------------------------------------------------------
# Booking form -> app/raw_pipeline.py -> model -> explanation
# ---------------------------------------------------------------------------
st.subheader("Enter booking details")

with st.form("raw_booking_form"):
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        hotel_type = st.selectbox("Hotel type", ["Resort Hotel", "City Hotel"])
        lead_time = st.number_input("Lead time (days)", min_value=0, value=45)
        arrival_year = st.number_input("Arrival year", min_value=2000, max_value=2100, value=2016)
        arrival_month = st.selectbox(
            "Arrival month",
            ["January", "February", "March", "April", "May", "June", "July",
             "August", "September", "October", "November", "December"],
            index=10,
        )
        arrival_week = st.number_input("Arrival week number", min_value=1, max_value=53, value=46)
        arrival_day = st.number_input("Arrival day of month", min_value=1, max_value=31, value=8)
        weekend_nights = st.number_input("Weekend nights", min_value=0, value=1)
        weeknights = st.number_input("Week nights", min_value=0, value=2)

    with c2:
        adults = st.number_input("Adults", min_value=0, value=2, step=1)
        children = st.number_input("Children", min_value=0, value=0, step=1)
        babies = st.number_input("Babies", min_value=0, value=0)
        meal = st.selectbox("Meal plan", ["BB", "FB", "HB", "SC", "Undefined"])
        country = st.text_input("Country (ISO-ish code)", value="PRT")
        market_segment = st.selectbox(
            "Market segment",
            ["Aviation", "Complementary", "Corporate", "Direct", "Groups",
             "Offline TA/TO", "Online TA", "Undefined"],
            index=3,
        )
        distribution_channel = st.selectbox(
            "Distribution channel", ["Corporate", "Direct", "GDS", "TA/TO", "Undefined"], index=1
        )
        is_repeated_guest = st.selectbox("Repeated guest?", [0, 1], format_func=lambda x: "Yes" if x else "No")

    with c3:
        prev_cancellations = st.number_input("Previous cancellations", min_value=0, value=0)
        prev_not_canceled = st.number_input("Previous bookings not canceled", min_value=0, value=0)
        reserved_room = st.selectbox("Reserved room type", ["A", "B", "C", "D", "E", "F", "G", "H", "L"])
        assigned_room = st.selectbox(
            "Assigned room type", ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L"]
        )
        booking_changes = st.number_input("Booking changes", min_value=0, value=0)
        deposit_type = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
        agent = st.number_input("Agent ID (0 = direct)", min_value=0, value=0, step=1)
        company = st.number_input("Company ID (0 = none)", min_value=0, value=0, step=1)

    with c4:
        waiting_list_days = st.number_input("Days in waiting list", min_value=0, value=0)
        customer_type = st.selectbox(
            "Customer type", ["Contract", "Group", "Transient", "Transient-Party"], index=2
        )
        adr = st.number_input("ADR (Average Daily Rate)", min_value=0.0, value=75.0)
        parking_spaces = st.number_input("Required car parking spaces", min_value=0, value=0)
        special_requests = st.number_input("Total special requests", min_value=0, value=1)

    submitted = st.form_submit_button("Predict cancellation risk", type="primary")

if submitted:
    raw_booking = {
        "HotelType": hotel_type,
        "LeadTime": lead_time,
        "ArrivalDateYear": arrival_year,
        "ArrivalDateMonth": arrival_month,
        "ArrivalDateWeekNumber": arrival_week,
        "ArrivalDateDayOfMonth": arrival_day,
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": weeknights,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "Meal": meal,
        "Country": country,
        "MarketSegment": market_segment,
        "DistributionChannel": distribution_channel,
        "IsRepeatedGuest": is_repeated_guest,
        "PreviousCancellations": prev_cancellations,
        "PreviousBookingsNotCanceled": prev_not_canceled,
        "ReservedRoomType": reserved_room,
        "AssignedRoomType": assigned_room,
        "BookingChanges": booking_changes,
        "DepositType": deposit_type,
        "Agent": agent,
        "Company": company,
        "DaysInWaitingList": waiting_list_days,
        "CustomerType": customer_type,
        "ADR": adr,
        "RequiredCarParkingSpaces": parking_spaces,
        "TotalOfSpecialRequests": special_requests,
    }

    try:
        pcs = raw_booking_to_pca(raw_booking)
        ordered_cols = [f"PC_{i}" for i in range(1, N_FEATURES_EXPECTED + 1)]
        X = pd.DataFrame([[pcs[c] for c in ordered_cols]], columns=ordered_cols)
        proba = float(loaded_bundle.model.predict_proba(X)[:, 1][0])
        render_explanation(raw_booking, proba)
    except RawPipelineError as e:
        st.error(f"Couldn't process this booking: {e}")
