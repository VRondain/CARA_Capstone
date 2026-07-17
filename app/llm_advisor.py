"""
Calls the user-selected LLM provider to turn a cancellation prediction +
its top contributing factors (app/factor_analysis.py) into a plain-English
explanation and actionable retention recommendations for hotel staff.

Deliberately implemented with plain HTTP calls (via `requests`) rather than
each provider's SDK, to avoid pulling in three extra heavyweight
dependencies for what is, for each provider, a single JSON POST.

API keys are only ever held in memory (Streamlit session state) for the
duration of the browser session — never written to disk by this module.
"""

from dataclasses import dataclass

import requests

REQUEST_TIMEOUT_SECONDS = 45

PROVIDER_MODELS: dict[str, list[str]] = {
    "OpenAI": ["gpt-5.6", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5", "gpt-4o-mini"],
    "Google Gemini": ["gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-3-pro", "gemini-2.5-flash"],
    "Anthropic Claude": ["claude-sonnet-5", "claude-opus-4-8", "claude-haiku-4-5-20251001", "claude-fable-5"],
}


class LLMError(RuntimeError):
    """Raised when a provider call fails (bad key, bad model, network error, etc.)."""


@dataclass
class Factor:
    label: str
    contribution: float


def build_prompt(raw_booking: dict, probability: float, risk_factors: list, protective_factors: list) -> str:
    def factor_lines(factors):
        if not factors:
            return "  (none identified)"
        return "\n".join(f"  - {f.label} (attribution: {f.contribution:+.3f})" for f in factors)

    booking_summary = (
        f"Hotel type: {raw_booking.get('HotelType')}\n"
        f"Lead time: {raw_booking.get('LeadTime')} days\n"
        f"Arrival: {raw_booking.get('ArrivalDateMonth')} {raw_booking.get('ArrivalDateYear')}\n"
        f"Stay length: {raw_booking.get('StaysInWeekendNights')} weekend nights, "
        f"{raw_booking.get('StaysInWeekNights')} weeknights\n"
        f"Guests: {raw_booking.get('Adults')} adults, {raw_booking.get('Children')} children, "
        f"{raw_booking.get('Babies')} babies\n"
        f"Market segment: {raw_booking.get('MarketSegment')} via {raw_booking.get('DistributionChannel')}\n"
        f"Deposit type: {raw_booking.get('DepositType')}\n"
        f"Customer type: {raw_booking.get('CustomerType')}\n"
        f"ADR: {raw_booking.get('ADR')}\n"
        f"Special requests: {raw_booking.get('TotalOfSpecialRequests')}, "
        f"Parking spaces: {raw_booking.get('RequiredCarParkingSpaces')}\n"
        f"Previous cancellations by this guest: {raw_booking.get('PreviousCancellations')}"
    )

    return f"""You are a hotel revenue management assistant. A machine learning model
predicted this booking has a {probability:.1%} probability of being canceled.

BOOKING DETAILS:
{booking_summary}

FACTORS INCREASING CANCELLATION RISK (from the model's explanation):
{factor_lines(risk_factors)}

FACTORS DECREASING CANCELLATION RISK (protective factors):
{factor_lines(protective_factors)}

Note: these factor attributions come from an approximate SHAP analysis
projected through a PCA-reduced feature space, so treat them as directional
signals rather than precise, individually causal effects.

Write a short, practical briefing for hotel staff with two parts:

1. **Why this prediction** — 2-4 sentences in plain English explaining the
   main drivers behind this cancellation risk level, referencing the
   factors above where relevant. Don't just restate the numbers — interpret
   them for someone without a data science background.

2. **Recommended actions** — 2-4 concrete, specific suggestions the hotel
   could offer this guest to reduce the likelihood of cancellation (e.g.
   flexible deposit terms, a complimentary upgrade or amenity, a
   confirmation touchpoint, a loyalty incentive). Tailor these to the
   specific booking details above, not generic advice. If the booking
   already has a low cancellation risk, say so plainly and keep
   recommendations minimal/optional rather than inventing urgency.

Keep the whole response under 200 words. Use the two headers above."""


def call_openai(api_key: str, model: str, prompt: str) -> str:
    try:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 500},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as e:
        raise LLMError(f"Network error calling OpenAI: {e}")

    if resp.status_code != 200:
        raise LLMError(f"OpenAI API error ({resp.status_code}): {resp.text[:500]}")

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected OpenAI response shape: {e}. Raw: {str(data)[:500]}")


def call_gemini(api_key: str, model: str, prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as e:
        raise LLMError(f"Network error calling Google Gemini: {e}")

    if resp.status_code != 200:
        raise LLMError(f"Gemini API error ({resp.status_code}): {resp.text[:500]}")

    data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected Gemini response shape: {e}. Raw: {str(data)[:500]}")


def call_anthropic(api_key: str, model: str, prompt: str) -> str:
    try:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={"model": model, "max_tokens": 600, "messages": [{"role": "user", "content": prompt}]},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as e:
        raise LLMError(f"Network error calling Anthropic: {e}")

    if resp.status_code != 200:
        raise LLMError(f"Anthropic API error ({resp.status_code}): {resp.text[:500]}")

    data = resp.json()
    try:
        return data["content"][0]["text"].strip()
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected Anthropic response shape: {e}. Raw: {str(data)[:500]}")


_PROVIDER_DISPATCH = {
    "OpenAI": call_openai,
    "Google Gemini": call_gemini,
    "Anthropic Claude": call_anthropic,
}


def generate_explanation(provider: str, api_key: str, model: str, prompt: str) -> str:
    if provider not in _PROVIDER_DISPATCH:
        raise LLMError(f"Unknown provider: {provider}")
    if not api_key:
        raise LLMError("No API key provided.")
    return _PROVIDER_DISPATCH[provider](api_key, model, prompt)
