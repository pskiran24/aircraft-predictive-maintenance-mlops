
"""Verify that the exported XGBoost model matches the MLflow champion."""

import numpy as np
import mlflow
import mlflow.xgboost
from xgboost import XGBRegressor

from src.data.loader import load_test_data, load_test_rul
from src.features.feature_engineering import prepare_test_data
from src.tracking.mlflow_config import TRACKING_URI, REGISTERED_MODEL_NAME

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPORTED_MODEL_PATH = (
    PROJECT_ROOT / "artifacts" / "deployment" / "champion.json"
)

def verify_export():
    mlflow.set_tracking_uri(TRACKING_URI)

    # Prepare the official FD001 test features.
    test_df = load_test_data()
    test_rul = load_test_rul()
    X_test, _ = prepare_test_data(test_df, test_rul)

    # Load the original MLflow champion.
    mlflow_model = mlflow.xgboost.load_model(
        f"models:/{REGISTERED_MODEL_NAME}@champion"
    )

    # Load the exported JSON model independently.
    exported_model = XGBRegressor()
    exported_model.load_model(str(EXPORTED_MODEL_PATH))

    # Compare predictions.
    original_predictions = mlflow_model.predict(X_test)
    exported_predictions = exported_model.predict(X_test)

    max_difference = np.max(
        np.abs(original_predictions - exported_predictions)
    )

    print("\nEXPORTED MODEL VERIFICATION")
    print("=" * 45)
    print("Test engines:", len(X_test))
    print("Original predictions:", original_predictions[:5])
    print("Exported predictions:", exported_predictions[:5])
    print("Maximum absolute difference:", max_difference)

    if np.allclose(
        original_predictions,
        exported_predictions,
        rtol=1e-5,
        atol=1e-5,
    ):
        print("\nSUCCESS: Exported model matches MLflow champion.")
    else:
        raise AssertionError(
            "Exported model predictions do not match MLflow champion."
        )

if __name__ == "__main__":
    verify_export()
