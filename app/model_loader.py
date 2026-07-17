"""
Loads the frozen model artifact and associated metadata for the API.

Kept deliberately separate from main.py so the loading/versioning logic can
be unit-tested and reused (e.g. by a batch scoring script) without spinning
up the FastAPI app.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger("cara_capstone.model_loader")

# Resolve paths relative to the repo root so this works identically whether
# run locally, in Docker, or from a different working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "best_model.pkl"
DEFAULT_HYPERPARAMS_PATH = REPO_ROOT / "models" / "optimal_model_hyperparameters.joblib"
DEFAULT_METRICS_PATH = REPO_ROOT / "models" / "training_metrics.json"

MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
HYPERPARAMS_PATH = Path(os.environ.get("HYPERPARAMS_PATH", DEFAULT_HYPERPARAMS_PATH))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", DEFAULT_METRICS_PATH))

N_FEATURES_EXPECTED = 33


class ModelBundle:
    """Holds the loaded model plus metadata needed by the API endpoints."""

    def __init__(self) -> None:
        self.model: Any = None
        self.hyperparameters: dict = {}
        self.metrics: dict = {}
        self.version: str = "unloaded"

    def load(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {MODEL_PATH}. "
                f"Ensure models/best_model.pkl is present (see README/DEPLOYMENT.md)."
            )

        logger.info("Loading model from %s", MODEL_PATH)
        self.model = joblib.load(MODEL_PATH)

        n_expected = getattr(self.model, "n_features_in_", None)
        if n_expected is not None and n_expected != N_FEATURES_EXPECTED:
            logger.warning(
                "Loaded model expects %s features, but API schema assumes %s. "
                "Update app/schemas.py N_COMPONENTS if the upstream pipeline changed.",
                n_expected,
                N_FEATURES_EXPECTED,
            )

        if HYPERPARAMS_PATH.exists():
            self.hyperparameters = joblib.load(HYPERPARAMS_PATH)
        else:
            logger.warning("Hyperparameters file not found at %s", HYPERPARAMS_PATH)

        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                self.metrics = json.load(f)
        else:
            logger.warning("Training metrics file not found at %s", METRICS_PATH)

        self.version = self._compute_version_hash()
        logger.info("Model loaded successfully. Version hash: %s", self.version)

    def _compute_version_hash(self) -> str:
        """Short hash of the model file bytes, used as a lightweight version id.

        This lets /health and /predict responses report exactly which artifact
        is serving traffic, which matters for the versioning/rollback plan in
        DEPLOYMENT.md (swap the file, the hash changes, you can confirm the
        rollout took effect).
        """
        h = hashlib.sha256()
        with open(MODEL_PATH, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:12]

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


# Module-level singleton used by main.py
bundle = ModelBundle()
