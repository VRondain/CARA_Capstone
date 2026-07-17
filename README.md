<p align="center">
  <img src="assets/cara_icon.png" width="120" alt="CARA icon" />
</p>

<h1 align="center">CARA</h1>
<p align="center"><strong>Cancellation Analysis for Reservations &amp; Accommodations</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue" alt="Python" />
  <img src="https://img.shields.io/badge/model-XGBoost-brightgreen" alt="Model" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688" alt="FastAPI" />
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B" alt="Streamlit" />
  <img src="https://img.shields.io/badge/tests-31%20passing-success" alt="Tests" />
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License" />
</p>

<p align="center">
  A machine learning system that predicts hotel booking cancellations before they happen —
  and tells hotel staff <em>why</em>, and what to do about it.
</p>

---

## What is CARA?

Roughly one in four hotel bookings never checks in. Every canceled reservation is a room that
sat unsold, or was resold at a discount under time pressure — and by the time a hotel finds out
a guest isn't coming, it's usually too late to do anything but absorb the loss.

CARA is an end-to-end machine learning system built to change that. Given a booking's details —
lead time, deposit type, market segment, guest history, and more — CARA estimates the probability
that booking will be canceled, *before* the cancellation happens. It goes a step further than a
plain probability score: using SHAP-based factor analysis and an LLM of your choice (OpenAI,
Google Gemini, or Anthropic Claude), CARA explains *which* booking characteristics are driving
the risk and suggests concrete, tailored actions — a flexible deposit policy, a complimentary
upgrade, a confirmation touchpoint — that a hotel could offer to keep the reservation.

This repository contains the full project: the data pipeline that turns 119K+ raw bookings into
a trained model, the model itself, and two ways to run it locally — a point-and-click Streamlit
app and a production-style FastAPI service.

## What you'll find in this repo

- **A complete, reproducible ML pipeline** — six notebooks covering data cleaning, exploratory
  analysis, feature engineering, feature selection, dimensionality reduction, and model training,
  each one runnable end-to-end from the raw H1/H2 hotel booking datasets.
- **A trained, evaluated model** — five algorithms compared head-to-head, with the winning tuned
  XGBoost classifier frozen as a deployable artifact.
- **Two working apps, not just a notebook** — a Streamlit UI for interactive use and a FastAPI
  service with a documented REST contract, both backed by the same prediction and preprocessing
  code so results are guaranteed identical either way.
- **AI-generated, human-readable explanations** — not just "62% likely to cancel," but *why*,
  and what a hotel could realistically do about it.
- **Real deployment practices** — Docker support, a pytest suite with CI on every push, MLflow
  experiment tracking, and documented monitoring/versioning/rollback plans, not just a model file
  thrown over the wall.

## Results

Five models were trained and compared on a held-out validation set; a hyperparameter-tuned
XGBoost classifier was selected as the final model.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.803 | 0.718 | 0.471 | 0.569 | 0.822 |
| Decision Tree | 0.748 | 0.544 | 0.555 | 0.549 | 0.689 |
| Random Forest | 0.800 | 0.685 | 0.512 | 0.586 | 0.823 |
| XGBoost (Untuned) | 0.809 | 0.701 | 0.538 | 0.609 | 0.841 |
| **XGBoost (Tuned) — selected** | **0.814** | **0.713** | **0.548** | **0.620** | **0.850** |

Trained on 69,124 bookings, validated on 17,282, using 33 PCA-reduced components distilled from
54 engineered features (from an original 89) — see [`docs/data_dictionary.md`](docs/data_dictionary.md)
for the full feature lineage.

## How it works

```
Raw bookings (H1.csv + H2.csv, 119K+ rows)
        │
        ▼  Data cleaning, outlier handling
        ▼  Domain feature engineering + encoding
        ▼  Consensus feature selection (filter + wrapper + embedded)
        ▼  PCA dimensionality reduction
        ▼  XGBoost training + hyperparameter tuning
        │
        ▼
   Trained model (models/best_model.pkl)
        │
        ├──▶ Streamlit app  ──┐
        │                     ├──▶ SHAP factor analysis ──▶ LLM explanation
        └──▶ FastAPI service ─┘         & recommendations
```

Both interfaces accept either raw booking fields (the app handles all preprocessing internally)
or pre-computed PCA components directly, for callers who already have them.

## Try it yourself

```bash
git clone https://github.com/VRondain/CARA_Capstone.git
cd CARA_Capstone
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

That opens CARA's UI in your browser — fill in a booking, get a prediction, and (optionally, with
your own LLM API key) an AI-generated explanation of what's driving the risk and what to do about
it. No Docker, no separate server, no cloud account required.

Prefer a REST API instead? See [`DEPLOYMENT.md`](DEPLOYMENT.md) for the FastAPI and Docker setup.

## Demo

[Watch the demo video](demo/CARA_Demo_VRondain.mov)

## Repository structure

| Path | What's there |
|---|---|
| [`notebooks/`](notebooks/) | The six-notebook pipeline (raw data to trained model), plus a Step 9 notebook documenting the LLM-explanation feature |
| [`app/`](app/) | Shared prediction logic: model loading, raw-feature preprocessing, SHAP factor analysis, LLM integration, FastAPI service |
| [`streamlit_app.py`](streamlit_app.py) | The interactive UI |
| [`models/`](models/) | The frozen model artifact, hyperparameters, and validation metrics |
| [`tests/`](tests/) | 31 automated tests covering the API, the raw-feature pipeline (verified numerically identical to the notebooks), the LLM integrations, and the Streamlit app |
| [`data/`](data/) | Raw data (`H1.csv`/`H2.csv`) and all intermediate pipeline outputs, committed at every stage |
| [`reports/`](reports/) | Technical and business presentation decks |
| [`demo/`](demo/) | `CARA_Demo_VRondain.mov` — screen-capture demo of the app |
| [`docs/`](docs/) | Data dictionary and feature lineage |

## Documentation

- **[DEPLOYMENT.md](DEPLOYMENT.md)** — installation, running locally (Streamlit/FastAPI/Docker), and reproducing the pipeline from scratch
- **[MONITORING.md](MONITORING.md)** — what to monitor in production, alerting thresholds, and the versioning/rollback plan
- **[docs/data_dictionary.md](docs/data_dictionary.md)** — every raw and engineered feature, explained

## Tech stack

**ML/Data:** pandas, scikit-learn, XGBoost, SHAP, category_encoders
**Serving:** FastAPI, Streamlit, Docker
**Explainability:** SHAP TreeExplainer + OpenAI / Google Gemini / Anthropic Claude
**MLOps:** MLflow, pytest, GitHub Actions CI, ruff

## License

MIT — see [LICENSE](LICENSE) for details.

## Author

Built by Victorino Rondain III as an AI and Machine Learning capstone project.
