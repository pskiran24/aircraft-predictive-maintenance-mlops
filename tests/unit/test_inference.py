
import json

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import MODEL_FEATURES
from src.inference import predict as inference


class MockModel:
    """Mock XGBoost model for testing inference."""

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)
        self.received_features = None

    def predict(self, features):
        self.received_features = features.copy()
        return self.predictions


def create_valid_input():
    """Create one valid synthetic engine observation."""

    data = {
        feature: [float(index + 1)]
        for index, feature in enumerate(MODEL_FEATURES)
    }

    data["unit_id"] = [1]
    data["cycle"] = [31]

    return pd.DataFrame(data)


# --------------------------------------------------
# INPUT VALIDATION TESTS
# --------------------------------------------------

def test_valid_input_returns_18_features():
    df = create_valid_input()

    result = inference.validate_input(df)

    assert result.shape == (1, 18)
    assert result.columns.tolist() == MODEL_FEATURES


def test_input_features_are_ordered_correctly():
    df = create_valid_input()

    # Deliberately shuffle the columns.
    df = df[df.columns[::-1]]

    result = inference.validate_input(df)

    assert result.columns.tolist() == MODEL_FEATURES


def test_non_dataframe_input_raises_error():
    with pytest.raises(TypeError):
        inference.validate_input([1, 2, 3])


def test_empty_dataframe_raises_error():
    df = pd.DataFrame(columns=MODEL_FEATURES)

    with pytest.raises(ValueError, match="empty"):
        inference.validate_input(df)


def test_missing_features_raise_error():
    df = create_valid_input()
    df = df.drop(columns=["sensor_2"])

    with pytest.raises(ValueError, match="Missing required features"):
        inference.validate_input(df)


def test_null_values_raise_error():
    df = create_valid_input()
    df.loc[0, "sensor_2"] = np.nan

    with pytest.raises(ValueError, match="missing"):
        inference.validate_input(df)


def test_non_numeric_values_raise_error():
    df = create_valid_input()
    df["sensor_2"] = "invalid"

    with pytest.raises(ValueError):
        inference.validate_input(df)


def test_infinite_values_raise_error():
    df = create_valid_input()
    df.loc[0, "sensor_2"] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        inference.validate_input(df)


# --------------------------------------------------
# PREDICTION TESTS
# --------------------------------------------------

def test_prediction_returns_expected_output():
    df = create_valid_input()
    model = MockModel([85.5])

    result = inference.predict_rul(df, model=model)

    assert len(result) == 1
    assert result.loc[0, "predicted_RUL"] == 85.5
    assert result.loc[0, "unit_id"] == 1
    assert result.loc[0, "cycle"] == 31


def test_negative_prediction_is_clipped_to_zero():
    df = create_valid_input()
    model = MockModel([-10.0])

    result = inference.predict_rul(df, model=model)

    assert result.loc[0, "predicted_RUL"] == 0


def test_prediction_receives_features_in_correct_order():
    df = create_valid_input()
    model = MockModel([50.0])

    inference.predict_rul(df, model=model)

    assert model.received_features.columns.tolist() == MODEL_FEATURES


def test_model_is_loaded_when_not_provided(monkeypatch):
    df = create_valid_input()
    model = MockModel([75.0])

    monkeypatch.setattr(
        inference,
        "load_champion_model",
        lambda: model,
    )

    result = inference.predict_rul(df)

    assert result.loc[0, "predicted_RUL"] == 75.0


# --------------------------------------------------
# MODEL LOADING TESTS
# --------------------------------------------------

def test_missing_model_file_raises_error(tmp_path, monkeypatch):
    model_path = tmp_path / "missing.json"
    manifest_path = tmp_path / "manifest.json"

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    monkeypatch.setattr(inference, "MANIFEST_PATH", manifest_path)

    with pytest.raises(FileNotFoundError, match="Deployment model not found"):
        inference.load_champion_model()


def test_missing_manifest_raises_error(tmp_path, monkeypatch):
    model_path = tmp_path / "champion.json"
    manifest_path = tmp_path / "missing_manifest.json"

    model_path.write_text("placeholder", encoding="utf-8")

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    monkeypatch.setattr(inference, "MANIFEST_PATH", manifest_path)

    with pytest.raises(FileNotFoundError, match="Model manifest not found"):
        inference.load_champion_model()


def test_manifest_feature_mismatch_raises_error(tmp_path, monkeypatch):
    model_path = tmp_path / "champion.json"
    manifest_path = tmp_path / "manifest.json"

    model_path.write_text("placeholder", encoding="utf-8")

    manifest = {
        "features": ["cycle", "sensor_2"],
        "model_name": "test-model",
        "model_version": "1",
        "training_run_id": "test-run",
    }

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    monkeypatch.setattr(inference, "MODEL_PATH", model_path)
    monkeypatch.setattr(inference, "MANIFEST_PATH", manifest_path)

    with pytest.raises(ValueError, match="feature list does not match"):
        inference.load_champion_model()
