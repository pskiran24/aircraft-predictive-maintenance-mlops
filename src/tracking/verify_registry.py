
"""Verify registered models in the MLflow Model Registry."""

from mlflow import MlflowClient

from src.tracking.mlflow_config import (
    TRACKING_URI,
    REGISTERED_MODEL_NAME,
)


def verify_registered_model():

    client = MlflowClient(
        tracking_uri=TRACKING_URI
    )

    print("\nMLFLOW MODEL REGISTRY VERIFICATION")
    print("=" * 50)

    # Retrieve registered model.
    registered_model = client.get_registered_model(
        REGISTERED_MODEL_NAME
    )

    print("Model name:", registered_model.name)
    print("Creation timestamp:", registered_model.creation_timestamp)

    # Retrieve all registered versions.
    versions = client.search_model_versions(
        f"name='{REGISTERED_MODEL_NAME}'"
    )

    print("\nREGISTERED MODEL VERSIONS")
    print("-" * 50)

    for version in versions:
        print("Version:", version.version)
        print("Status:", version.status)
        print("Run ID:", version.run_id)
        print("Source:", version.source)
        print("-" * 50)

    print("Total registered versions:", len(versions))


if __name__ == "__main__":
    verify_registered_model()
