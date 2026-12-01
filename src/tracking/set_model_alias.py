
"""Assign an MLflow model alias to a registered model version."""

from mlflow import MlflowClient

from src.tracking.mlflow_config import (
    TRACKING_URI,
    REGISTERED_MODEL_NAME,
)


def set_champion_alias(version: str = "1"):

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    # Verify that the requested model version exists.
    model_version = client.get_model_version(
        name=REGISTERED_MODEL_NAME,
        version=version,
    )

    if model_version.status != "READY":
        raise RuntimeError(
            f"Model version {version} is not READY."
        )

    # Assign champion alias.
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="champion",
        version=version,
    )

    print("Champion alias assigned successfully!")
    print("Model:", REGISTERED_MODEL_NAME)
    print("Version:", version)
    print("Alias: champion")


if __name__ == "__main__":
    set_champion_alias()
