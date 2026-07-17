"""
Basic API tests. Run with: pytest -v

These are intentionally lightweight (the CI "unit tests" checklist item for
Step 8), not a full model-quality test suite. They check that the service
starts, loads the model, and responds correctly to well-formed and
malformed requests.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model_loader import N_FEATURES_EXPECTED

VALID_ROW = {f"PC_{i}": 0.1 * i for i in range(1, N_FEATURES_EXPECTED + 1)}

FIXTURES_DIR = "models/raw_pipeline_artifacts"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "service" in r.json()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert isinstance(body["model_version"], str) and len(body["model_version"]) > 0


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["n_features_expected"] == N_FEATURES_EXPECTED
    assert "hyperparameters" in body


def test_predict_valid_input(client):
    r = client.post("/predict", json=VALID_ROW)
    assert r.status_code == 200
    body = r.json()
    assert body["is_canceled_prediction"] in (0, 1)
    assert 0.0 <= body["cancellation_probability"] <= 1.0
    assert isinstance(body["model_version"], str)


def test_predict_missing_fields_returns_422(client):
    incomplete = {"PC_1": 0.5, "PC_2": 0.2}  # missing the rest
    r = client.post("/predict", json=incomplete)
    assert r.status_code == 422


def test_predict_wrong_type_returns_422(client):
    bad = dict(VALID_ROW)
    bad["PC_1"] = "not-a-number"
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_extra_fields_ignored_or_rejected(client):
    # Pydantic default behavior: extra fields are ignored unless configured
    # otherwise. This just documents current behavior so a future change is
    # a deliberate decision, not a silent regression.
    extra = dict(VALID_ROW)
    extra["unexpected_field"] = 123
    r = client.post("/predict", json=extra)
    assert r.status_code == 200


def test_predict_raw_valid_booking_matches_predict(client):
    raw_row = pd.read_csv(f"{FIXTURES_DIR}/_raw_val_row0_reference.csv").iloc[0].to_dict()

    r = client.post("/predict/raw", json=raw_row)
    assert r.status_code == 200
    raw_body = r.json()
    assert raw_body["is_canceled_prediction"] in (0, 1)
    assert 0.0 <= raw_body["cancellation_probability"] <= 1.0

    from app.raw_pipeline import raw_booking_to_pca

    pcs = raw_booking_to_pca(raw_row)
    r2 = client.post("/predict", json=pcs)
    assert r2.status_code == 200
    assert r2.json()["cancellation_probability"] == raw_body["cancellation_probability"]


def test_predict_raw_missing_field_returns_422(client):
    raw_row = pd.read_csv(f"{FIXTURES_DIR}/_raw_val_row0_reference.csv").iloc[0].to_dict()
    del raw_row["LeadTime"]
    r = client.post("/predict/raw", json=raw_row)
    assert r.status_code == 422


def test_predict_raw_invalid_hotel_type_returns_422(client):
    raw_row = pd.read_csv(f"{FIXTURES_DIR}/_raw_val_row0_reference.csv").iloc[0].to_dict()
    raw_row["HotelType"] = "Not A Real Hotel"
    r = client.post("/predict/raw", json=raw_row)
    assert r.status_code == 422
