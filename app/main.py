"""
CARA Capstone — Hotel Booking Cancellation Prediction API

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

See DEPLOYMENT.md for full install/run/Docker instructions.
"""

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from app.model_loader import bundle, N_FEATURES_EXPECTED
from app.raw_pipeline import raw_booking_to_pca, RawPipelineError
from app.schemas import (
    BookingFeatures,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    RawBookingInput,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cara_capstone.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup rather than per-request.
    try:
        bundle.load()
    except FileNotFoundError as e:
        # Don't crash the process — let /health report the problem so the
        # container shows as unhealthy instead of failing to start silently.
        logger.error("Model failed to load at startup: %s", e)
    yield


app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description=(
        "Serves the tuned XGBoost model from the CARA Capstone project. "
        "Predicts booking cancellation probability from 33 PCA-reduced features."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["meta"])
def root():
    return {
        "service": "hotel-booking-cancellation-api",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(
        status="ok" if bundle.is_loaded else "degraded",
        model_loaded=bundle.is_loaded,
        model_version=bundle.version,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["meta"])
def model_info():
    if not bundle.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check /health.")
    return ModelInfoResponse(
        model_type=type(bundle.model).__name__,
        n_features_expected=N_FEATURES_EXPECTED,
        hyperparameters=bundle.hyperparameters,
        trained_metrics=bundle.metrics,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(features: BookingFeatures):
    if not bundle.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check /health.")

    ordered_cols = [f"PC_{i}" for i in range(1, N_FEATURES_EXPECTED + 1)]
    row = {col: getattr(features, col) for col in ordered_cols}
    X = pd.DataFrame([row], columns=ordered_cols)
    return _run_inference(X)


@app.post("/predict/raw", response_model=PredictionResponse, tags=["inference"])
def predict_raw(booking: RawBookingInput):
    """
    Accepts raw booking fields (LeadTime, Country, ADR, etc.) instead of
    pre-computed PCA components. Internally applies the exact fitted
    encoder/scaler/PCA objects from notebooks 03c/03e (see
    app/raw_pipeline.py) before running inference — verified to numerically
    match the notebook pipeline in tests/test_raw_pipeline.py.
    """
    if not bundle.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check /health.")

    try:
        pcs = raw_booking_to_pca(booking.model_dump())
    except RawPipelineError as e:
        raise HTTPException(status_code=422, detail=str(e))

    ordered_cols = [f"PC_{i}" for i in range(1, N_FEATURES_EXPECTED + 1)]
    X = pd.DataFrame([pcs], columns=ordered_cols)
    return _run_inference(X)


def _run_inference(X: pd.DataFrame) -> PredictionResponse:
    try:
        proba = float(bundle.model.predict_proba(X)[:, 1][0])
    except Exception as e:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    prediction = int(proba >= 0.5)

    return PredictionResponse(
        is_canceled_prediction=prediction,
        cancellation_probability=round(proba, 6),
        model_version=bundle.version,
    )
