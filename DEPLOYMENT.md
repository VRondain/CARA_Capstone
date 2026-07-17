# Deployment Guide

This document covers installing and running the Hotel Booking Cancellation
Prediction API locally, either directly with Python or via Docker.

## What this API does

Serves the tuned XGBoost model (`models/best_model.pkl`) trained in
`notebooks/04_Model_Implementation.ipynb`. Two ways to get a prediction:

- **`POST /predict`** — send the 33 PCA-reduced features (`PC_1`...`PC_33`)
  directly, if you already have them.
- **`POST /predict/raw`** — send raw booking fields (`LeadTime`, `Country`,
  `ADR`, etc.) and the API applies the exact fitted preprocessing chain
  (encoding, scaling, PCA) from notebooks 03c/03e internally, via
  `app/raw_pipeline.py`. This is the endpoint to use if you're integrating
  with a reservation system that has raw booking data — no need to
  replicate the feature pipeline yourself. Numerically verified to produce
  identical output to the notebook pipeline (`tests/test_raw_pipeline.py`).

Both endpoints load `models/raw_pipeline_artifacts/` (fitted
OneHotEncoder, TargetEncoder, two StandardScalers, and PCA) — these are
serialized by dedicated cells appended to the end of notebooks 03c and 03e,
and are required for `/predict/raw` to work.

---

## Prerequisites (all options)

- Python 3.11 or 3.12
- **macOS only:** XGBoost's compiled library requires the OpenMP runtime,
  which doesn't ship with macOS by default:
  ```bash
  brew install libomp
  ```
  Without this, importing the model raises `XGBoostError: XGBoost Library
  (libxgboost.dylib) could not be loaded` / `Library not loaded: @rpath/libomp.dylib`.
  (Not needed on Linux or Windows.)
- **Avoid installing into anaconda's base environment.** Use a dedicated
  virtual environment (see Option A/B below) — mixing pip-installed
  packages into anaconda's base Python is a common source of scipy/
  scikit-learn/statsmodels version conflicts (e.g. `ImportError: cannot
  import name '_lazywhere' from 'scipy._lib._util'`).

---

## Option A: Streamlit app (fastest — no Docker, no separate API server)

### Prerequisites
- Python 3.11 or 3.12

### Steps

```bash
git clone https://github.com/VRondain/CARA_Capstone.git
cd CARA_Capstone
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

This opens a browser tab (usually http://localhost:8501) with **CARA**
(Cancellation Analysis for Reservations & Accommodations) — a form-based UI
for entering booking details and getting a cancellation prediction. It
loads `models/best_model.pkl` and `models/raw_pipeline_artifacts/` directly
(reusing `app/model_loader.py` and `app/raw_pipeline.py`, the same code the
FastAPI app uses — predictions from either interface are identical).

**AI-generated explanations (optional):** below each prediction, CARA can
generate a plain-English explanation of the main contributing factors plus
concrete retention recommendations (e.g. flexible deposit terms, a
complimentary upgrade) tailored to that specific booking. This requires an
LLM API key, configured in the sidebar:
- **LLM Provider** — OpenAI, Google Gemini, or Anthropic Claude
- **API Key** — entered as a password field (with a "show" toggle); kept
  only in the browser session's memory, never written to disk, and cleared
  when you close or restart the app
- **Model** — a dropdown of current models for the selected provider

Without an API key configured, predictions still work — you'll just see the
raw ranked list of contributing factors instead of an AI-written narrative.

The factor analysis behind this (`app/factor_analysis.py`) uses SHAP on the
model's PCA-component inputs, then projects those attributions back through
the PCA loadings to approximate which raw booking fields mattered most —
documented as an approximation in that module's docstring, since it's not
exact SHAP on the original features.

---

## Option B: Run the FastAPI service locally with Python

### Prerequisites
- Python 3.11 or 3.12
- Git

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/VRondain/CARA_Capstone.git
cd CARA_Capstone

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install API dependencies
#    (use requirements.txt instead if you also want to run the notebooks,
#    or requirements-streamlit.txt for the Streamlit app instead)
pip install -r requirements-api.txt

# 4. Run the API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API is now running at http://localhost:8000

- Interactive docs (Swagger UI): http://localhost:8000/docs
- Health check: http://localhost:8000/health

### Quick test

```bash
curl http://localhost:8000/health

# Option 1: raw booking fields (easier — no PCA math required)
curl -X POST http://localhost:8000/predict/raw \
  -H "Content-Type: application/json" \
  -d '{
    "HotelType": "Resort Hotel", "LeadTime": 45, "ArrivalDateYear": 2016,
    "ArrivalDateMonth": "November", "ArrivalDateWeekNumber": 46,
    "ArrivalDateDayOfMonth": 8, "StaysInWeekendNights": 1, "StaysInWeekNights": 2,
    "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
    "MarketSegment": "Direct", "DistributionChannel": "Direct",
    "IsRepeatedGuest": 0, "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
    "AssignedRoomType": "A", "BookingChanges": 0, "DepositType": "No Deposit",
    "Agent": 0, "Company": 0, "DaysInWaitingList": 0, "CustomerType": "Transient",
    "ADR": 75.0, "RequiredCarParkingSpaces": 0, "TotalOfSpecialRequests": 1
  }'

# Option 2: pre-computed PCA components
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PC_1": 0.5, "PC_2": -0.2, "PC_3": 1.1, ... "PC_33": 0.0}'
```
(Easiest way to build either payload: use the `/docs` Swagger UI, which
auto-generates the request schema and lets you fill in values
interactively.)

---

## Option C: Run with Docker

### Prerequisites
- Docker installed and running

### Steps

```bash
# From the repo root
docker build -t cara-capstone-api .
docker run -p 8000:8000 cara-capstone-api
```

The API is now running at http://localhost:8000, same endpoints as above.

To run in the background:
```bash
docker run -d -p 8000:8000 --name cara-api cara-capstone-api
docker logs -f cara-api      # view logs
docker stop cara-api         # stop
```

**Note:** the Docker image was built and its logic verified in this
project's sandbox, but the actual `docker build`/`docker run` commands
should be run and confirmed on your machine, since this sandbox doesn't
have Docker available to test end-to-end.

---

## Reproducing the full pipeline (optional)

If you want to regenerate the model from scratch instead of using the
committed `models/best_model.pkl`:

```bash
pip install -r requirements.txt   # full pipeline deps, not just the API
jupyter nbconvert --to notebook --execute notebooks/03a_Problem_Statement_and_Data_Cleaning.ipynb
jupyter nbconvert --to notebook --execute notebooks/03b_EDA.ipynb
jupyter nbconvert --to notebook --execute notebooks/03c_Feature_Engineering.ipynb
jupyter nbconvert --to notebook --execute notebooks/03d_Feature_Selection.ipynb
jupyter nbconvert --to notebook --execute notebooks/03e_Dimensionality_Reduction.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_Model_Implementation.ipynb
```

Run them in that exact order — each notebook reads the CSV the previous one
wrote (see README.md for the full data flow diagram). This regenerates
`models/best_model.pkl`, `models/optimal_model_hyperparameters.joblib`, and
the intermediate CSVs under `data/processed/`.

---

## Experiment tracking (MLflow)

```bash
pip install -r requirements.txt
python src/track_experiment.py
mlflow ui --backend-store-uri ./mlruns   # view at http://localhost:5000
```

This logs the current model's hyperparameters and metrics (plus all
candidate models compared during training) as an MLflow run, without
re-training.

---

## Versioning & rollback plan

- `models/best_model.pkl` is the single active artifact the API loads at
  startup. `/health` and every `/predict` response report a short SHA-256
  hash (`model_version`) computed from that file, so you can always confirm
  exactly which artifact is serving traffic.
- To roll back: replace `models/best_model.pkl` with a previously-saved
  version (keep old ones around, e.g. `models/best_model_v1.pkl`,
  `models/best_model_v2.pkl`) and restart the service. The `/health`
  endpoint's `model_version` hash will change, confirming the swap took
  effect.
- For Docker deployments, tag images by model version
  (`docker build -t cara-capstone-api:v1 .`) so a rollback is just running
  the previous image tag.
- MLflow's `mlruns/` directory keeps a permanent record of every tracked
  run's params/metrics, so you can always identify which run produced which
  artifact.

See `MONITORING.md` for what to watch once this is running continuously.
