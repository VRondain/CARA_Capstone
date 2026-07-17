FROM python:3.12-slim

WORKDIR /repo

# System deps needed by xgboost/shap wheels on slim images.
# libgomp1 is the Linux OpenMP runtime XGBoost's compiled library links
# against (the macOS/Homebrew equivalent is libomp; not needed there since
# this only affects the Docker image, not local Mac runs).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install only what the API needs at runtime (not the full notebook stack)
# to keep the image lean. See requirements.txt for the full pipeline deps
# used during development/training.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ ./app/
COPY models/best_model.pkl models/optimal_model_hyperparameters.joblib models/training_metrics.json ./models/
COPY models/raw_pipeline_artifacts/ ./models/raw_pipeline_artifacts/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
