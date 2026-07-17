"""
Tests app/llm_advisor.py's request construction and response parsing for
all three providers, using mocked HTTP responses (no real API keys or
network calls needed/used).
"""

from unittest.mock import MagicMock, patch

import pytest

from app.llm_advisor import (
    LLMError,
    PROVIDER_MODELS,
    build_prompt,
    call_anthropic,
    call_gemini,
    call_openai,
    generate_explanation,
)


def test_provider_models_nonempty_for_each_provider():
    assert set(PROVIDER_MODELS.keys()) == {"OpenAI", "Google Gemini", "Anthropic Claude"}
    for provider, models in PROVIDER_MODELS.items():
        assert len(models) > 0, f"{provider} has no models listed"


def test_build_prompt_includes_key_fields():
    raw_booking = {"HotelType": "Resort Hotel", "LeadTime": 10, "ArrivalDateMonth": "May",
                    "ArrivalDateYear": 2026, "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
                    "Adults": 2, "Children": 0, "Babies": 0, "MarketSegment": "Direct",
                    "DistributionChannel": "Direct", "DepositType": "No Deposit",
                    "CustomerType": "Transient", "ADR": 100.0, "TotalOfSpecialRequests": 1,
                    "RequiredCarParkingSpaces": 0, "PreviousCancellations": 0}
    prompt = build_prompt(raw_booking, 0.35, [], [])
    assert "35.0%" in prompt
    assert "Resort Hotel" in prompt
    assert "Recommended actions" in prompt


@patch("app.llm_advisor.requests.post")
def test_call_openai_parses_response(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"choices": [{"message": {"content": "explanation text"}}]}
    mock_post.return_value = mock_resp

    result = call_openai("fake-key", "gpt-5.6", "prompt")

    assert result == "explanation text"
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["json"]["model"] == "gpt-5.6"
    assert call_kwargs["headers"]["Authorization"] == "Bearer fake-key"


@patch("app.llm_advisor.requests.post")
def test_call_openai_raises_on_error_status(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 401
    mock_resp.text = "invalid api key"
    mock_post.return_value = mock_resp

    with pytest.raises(LLMError, match="401"):
        call_openai("bad-key", "gpt-5.6", "prompt")


@patch("app.llm_advisor.requests.post")
def test_call_gemini_parses_response(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": "gemini reply"}]}}]}
    mock_post.return_value = mock_resp

    result = call_gemini("fake-key", "gemini-3.5-flash", "prompt")

    assert result == "gemini reply"
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["headers"]["x-goog-api-key"] == "fake-key"
    assert "gemini-3.5-flash" in mock_post.call_args.args[0]


@patch("app.llm_advisor.requests.post")
def test_call_anthropic_parses_response(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"content": [{"text": "claude reply"}]}
    mock_post.return_value = mock_resp

    result = call_anthropic("fake-key", "claude-sonnet-5", "prompt")

    assert result == "claude reply"
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["headers"]["x-api-key"] == "fake-key"
    assert call_kwargs["json"]["model"] == "claude-sonnet-5"


def test_generate_explanation_rejects_missing_key():
    with pytest.raises(LLMError, match="No API key"):
        generate_explanation("OpenAI", "", "gpt-5.6", "prompt")


def test_generate_explanation_rejects_unknown_provider():
    with pytest.raises(LLMError, match="Unknown provider"):
        generate_explanation("NotAProvider", "key", "model", "prompt")


@patch("app.llm_advisor.requests.post")
def test_generate_explanation_dispatches_to_correct_provider(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"content": [{"text": "claude reply"}]}
    mock_post.return_value = mock_resp

    result = generate_explanation("Anthropic Claude", "fake-key", "claude-sonnet-5", "prompt")
    assert result == "claude reply"
