"""
Tests the Streamlit app using Streamlit's built-in AppTest harness (no
browser needed). Run with: pytest tests/test_streamlit_app.py -v
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=90)
    return at


def test_app_loads_without_exceptions(app):
    assert not app.exception
    header_markdown = [m.value for m in app.markdown if "CARA" in m.value]
    assert len(header_markdown) >= 1


def test_full_app_name_beside_title_not_below(app):
    # The tagline should be in the same header block as "CARA" (side by
    # side via flex layout), not a separate st.caption() underneath.
    header_markdown = [m.value for m in app.markdown if "CARA</span>" in m.value]
    assert len(header_markdown) == 1
    assert "Cancellation Analysis for Reservations &amp; Accommodations" in header_markdown[0]


def test_icon_embedded_in_header(app):
    header_markdown = [m.value for m in app.markdown if "CARA</span>" in m.value]
    assert len(header_markdown) == 1
    assert "data:image/png;base64," in header_markdown[0]


def test_no_pca_tab_present(app):
    # The advanced PCA-input tab was removed; there should be exactly one
    # submit button (the raw booking form), not two.
    assert not app.exception
    assert not any(b.label == "Predict from PCA components" for b in app.button)


def test_sidebar_has_llm_configuration_not_model_status(app):
    # Old "Model status"/"Validation metrics"/"Hyperparameters" sidebar
    # content should be gone, replaced by LLM Configuration.
    headers = [h.value for h in app.header]
    assert any("LLM Configuration" in h for h in headers)
    subheaders = [s.value for s in app.subheader]
    assert not any("Validation metrics" in s for s in subheaders)


def test_llm_provider_dropdown_has_three_options(app):
    provider_select = app.selectbox(key="llm_provider")
    assert set(provider_select.options) == {"OpenAI", "Google Gemini", "Anthropic Claude"}


def test_llm_model_dropdown_changes_with_provider(app):
    model_select = app.selectbox(key="llm_model")
    openai_models = set(model_select.options)

    app.selectbox(key="llm_provider").set_value("Anthropic Claude").run(timeout=30)
    claude_models = set(app.selectbox(key="llm_model").options)

    assert openai_models != claude_models
    assert "claude-sonnet-5" in claude_models


def test_raw_booking_form_predicts_successfully_without_llm(app):
    submit_button = app.button(key="FormSubmitter:raw_booking_form-Predict cancellation risk")
    submit_button.click().run(timeout=30)

    assert not app.exception
    proba_metrics = [m for m in app.metric if m.label == "Cancellation probability"]
    assert len(proba_metrics) == 1
    assert proba_metrics[0].value.endswith("%")

    # No LLM key configured -> should fall back to the raw factor list
    info_messages = [i.value for i in app.info]
    assert any("Configure an LLM provider" in i for i in info_messages)
    markdown_values = [m.value for m in app.markdown]
    assert any("Factors increasing risk" in m for m in markdown_values)


def test_raw_booking_form_uses_llm_when_configured(app):
    with patch(
        "app.llm_advisor.generate_explanation",
        return_value="**Why this prediction**\n\nMocked explanation.\n\n**Recommended actions**\n\n- Do X.",
    ):
        app.text_input(key="llm_api_key").set_value("fake-test-key").run(timeout=30)

        submit_button = app.button(key="FormSubmitter:raw_booking_form-Predict cancellation risk")
        submit_button.click().run(timeout=30)

        assert not app.exception
        markdown_values = [m.value for m in app.markdown]
        assert any("Mocked explanation" in m for m in markdown_values)


def test_children_agent_company_are_integer_inputs(app):
    for widget_label in ["Children", "Agent ID (0 = direct)", "Company ID (0 = none)"]:
        matches = [ni for ni in app.number_input if ni.label == widget_label]
        assert len(matches) == 1, f"Expected exactly one '{widget_label}' input"
        # Streamlit number_input with an int default/step renders int values
        assert isinstance(matches[0].value, int), f"{widget_label} should be an integer input"
