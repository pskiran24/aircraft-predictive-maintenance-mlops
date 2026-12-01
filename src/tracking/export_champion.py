
"""Export the MLflow champion model for container deployment."""

import json
from pathlib import Path

import mlflow
import mlflow.xgboost
from mlflow import MlflowClient

from src.features.feature_engineering import MODEL_FEATURES
from src.tracking.mlflow_config import (
    TRACKING_URI,
    REGISTERED_MODEL_NAME,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENT_DIR = PROJECT_ROOT / "artifacts" / "deployment"

MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}@champion"


def export_champion():
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient(tracking_uri=TRACKING_URI)

    # Retrieve the exact registered version assigned to champion.
    model_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
    )

    print("Exporting registered champion model...")
    print("Model:", REGISTERED_MODEL_NAME)
    print("Version:", model_version.version)
    print("Run ID:", model_version.run_id)

    # Load the registered model from MLflow.
    model = mlflow.xgboost.load_model(MODEL_URI)

    # Export in native XGBoost JSON format.
    model_path = DEPLOYMENT_DIR / "champion.json"
    model.save_model(str(model_path))

    # Save deployment metadata.
    manifest = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_version": str(model_version.version),
        "model_alias": "champion",
        "training_run_id": model_version.run_id,
        "model_format": "xgboost_json",
        "features": MODEL_FEATURES,
    }

    manifest_path = DEPLOYMENT_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\nExport successful!")
    print("Model file:", model_path)
    print("Model size:", model_path.stat().st_size, "bytes")
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    export_champion()
