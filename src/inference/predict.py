
"""Inference utilities for NASA C-MAPSS FD001."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.features.feature_engineering import MODEL_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEPLOYMENT_DIR = PROJECT_ROOT / "artifacts" / "deployment"
MODEL_PATH = DEPLOYMENT_DIR / "champion.json"
MANIFEST_PATH = DEPLOYMENT_DIR / "manifest.json"


def load_champion_model():
    """Load the exported champion model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Deployment model not found: {MODEL_PATH}. "
            "Run the champion export script first."
        )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Model manifest not found: {MANIFEST_PATH}"
        )

    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    if manifest["features"] != MODEL_FEATURES:
        raise ValueError(
            "Deployment model feature list does not match "
            "the application feature list."
        )

    model = XGBRegressor()
    model.load_model(str(MODEL_PATH))

    print("Deployment champion model loaded successfully!")
    print("Model:", manifest["model_name"])
    print("Version:", manifest["model_version"])
    print("Training run:", manifest["training_run_id"])

    return model


def validate_input(input_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and arrange input features."""

    if not isinstance(input_df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if input_df.empty:
        raise ValueError("Input DataFrame is empty.")

    missing_features = [
        feature for feature in MODEL_FEATURES
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    features = input_df.loc[:, MODEL_FEATURES].copy()

    if features.isnull().any().any():
        raise ValueError("Input contains missing feature values.")

    features = features.astype("float64")

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(
            "Input contains infinite or non-finite values."
        )

    return features


def predict_rul(
    input_df: pd.DataFrame,
    model=None,
) -> pd.DataFrame:
    """Predict Remaining Useful Life."""

    features = validate_input(input_df)

    if model is None:
        model = load_champion_model()

    predictions = model.predict(features)

    result = pd.DataFrame({
        "predicted_RUL": predictions
    })

    for column in ["unit_id", "cycle"]:
        if column in input_df.columns:
            result.insert(
                0,
                column,
                input_df[column].to_numpy()
            )

    result["predicted_RUL"] = (
        result["predicted_RUL"].clip(lower=0)
    )

    return result
