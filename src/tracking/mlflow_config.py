
"""MLflow configuration for the predictive maintenance project."""

import os
from pathlib import Path

import mlflow


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"

ARTIFACT_DIR = PROJECT_ROOT / "mlartifacts"

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ==================================================
# MLFLOW CONFIGURATION
# ==================================================

# Default: existing local SQLite database.
# Override using MLFLOW_TRACKING_URI environment variable.

DEFAULT_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    DEFAULT_TRACKING_URI,
)

EXPERIMENT_NAME = (
    "NASA-CMAPSS-FD001-Predictive-Maintenance"
)

REGISTERED_MODEL_NAME = (
    "NASA-CMAPSS-FD001-XGBoost"
)


# ==================================================
# CONFIGURATION FUNCTION
# ==================================================

def configure_mlflow():
    """
    Configure MLflow tracking and select the experiment.

    Supports:
    1. Local SQLite tracking.
    2. Remote MLflow tracking server.

    The tracking URI is controlled through the
    MLFLOW_TRACKING_URI environment variable.
    """

    mlflow.set_tracking_uri(TRACKING_URI)

    # Create or retrieve the experiment.
    experiment = mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    print("\nMLFLOW CONFIGURATION")
    print("=" * 50)

    print(
        f"MLflow version: {mlflow.__version__}"
    )

    print(
        f"Tracking URI: {mlflow.get_tracking_uri()}"
    )

    print(
        f"Experiment name: {EXPERIMENT_NAME}"
    )

    print(
        f"Experiment ID: {experiment.experiment_id}"
    )

    if TRACKING_URI.startswith("sqlite:///"):
        print("Tracking mode: Local SQLite")
        print(
            f"Database path: {MLFLOW_DB_PATH}"
        )
        print(
            f"Local artifact directory: {ARTIFACT_DIR}"
        )

    else:
        print("Tracking mode: Remote MLflow server")

    print("\nMLflow configured successfully!")

    return experiment
