
"""Verify the champion alias in MLflow."""

from mlflow import MlflowClient

from src.tracking.mlflow_config import (
    TRACKING_URI,
    REGISTERED_MODEL_NAME,
)


client = MlflowClient(
    tracking_uri=TRACKING_URI
)

model_version = client.get_model_version_by_alias(
    name=REGISTERED_MODEL_NAME,
    alias="champion",
)

print("Registered model:", model_version.name)
print("Champion version:", model_version.version)
print("Training run ID:", model_version.run_id)
print("Alias: champion")
