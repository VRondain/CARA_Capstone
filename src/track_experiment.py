"""
Logs the notebook 04 model run to MLflow for experiment tracking.

This is intentionally decoupled from the notebook itself: it reads the
already-frozen artifacts (models/best_model.pkl, hyperparameters,
training_metrics.json) rather than re-training, so it can be re-run any
time to (re-)register a run without paying the ~3.5 minute training cost.

Usage:
    python src/track_experiment.py

Then inspect results with:
    mlflow ui --backend-store-uri ./mlruns
"""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

MODEL_PATH = MODELS_DIR / "best_model.pkl"
HYPERPARAMS_PATH = MODELS_DIR / "optimal_model_hyperparameters.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.json"

EXPERIMENT_NAME = "hotel-booking-cancellation"


def main() -> None:
    mlflow.set_tracking_uri(f"file://{REPO_ROOT / 'mlruns'}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    hyperparameters = joblib.load(HYPERPARAMS_PATH) if HYPERPARAMS_PATH.exists() else {}
    with open(METRICS_PATH) as f:
        metrics_blob = json.load(f)

    model = joblib.load(MODEL_PATH)
    best_model_name = metrics_blob.get("best_model", "unknown")
    best_metrics = metrics_blob.get("all_models", {}).get(best_model_name, {})

    with mlflow.start_run(run_name=best_model_name):
        mlflow.log_params(hyperparameters)
        mlflow.log_param("n_pca_components", metrics_blob.get("n_pca_components"))
        mlflow.log_param("training_set_size", metrics_blob.get("training_set_size"))
        mlflow.log_param("validation_set_size", metrics_blob.get("validation_set_size"))

        for metric_name, value in best_metrics.items():
            mlflow.log_metric(metric_name, value)

        # Log every candidate model's metrics too, tagged for comparison,
        # so the MLflow UI shows the full model-selection picture, not just
        # the winner.
        for model_name, model_metrics in metrics_blob.get("all_models", {}).items():
            safe_model_name = (
                model_name.replace("(", "").replace(")", "").replace(" ", "_")
            )
            for metric_name, value in model_metrics.items():
                mlflow.log_metric(f"{safe_model_name}__{metric_name}", value)

        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(METRICS_PATH))

        print(f"Logged run for '{best_model_name}' to MLflow experiment '{EXPERIMENT_NAME}'.")
        print(f"Tracking URI: {mlflow.get_tracking_uri()}")


if __name__ == "__main__":
    main()
