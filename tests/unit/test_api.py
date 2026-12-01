
import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import main


class MockModel:
    """Mock model that returns a fixed RUL prediction."""

    def predict(self, features):
        return np.full(len(features), 42.5)


@pytest.fixture
def client(monkeypatch):
    """
    Create a test client without starting the application lifespan.

    This allows us to control model availability directly.
    """
    monkeypatch.setattr(main, "model", MockModel())

    return TestClient(main.app)


def create_valid_payload(unit_id=1, cycle=31):
    """Create a valid engine observation."""

    return {
        "unit_id": unit_id,
        "cycle": cycle,
        "setting_1": 0.0023,
        "setting_2": 0.0003,
        "sensor_2": 642.0,
        "sensor_3": 1585.0,
        "sensor_4": 1398.0,
        "sensor_6": 14.62,
        "sensor_7": 21.61,
        "sensor_8": 554.0,
        "sensor_9": 2388.0,
        "sensor_11": 9046.0,
        "sensor_12": 1.3,
        "sensor_13": 47.0,
        "sensor_14": 521.0,
        "sensor_15": 2388.0,
        "sensor_17": 392.0,
        "sensor_20": 39.0,
        "sensor_21": 23.4,
    }


# --------------------------------------------------
# ROOT AND HEALTH ENDPOINT TESTS
# --------------------------------------------------

def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "running"
    assert result["version"] == "1.0.0"
    assert "NASA C-MAPSS" in result["message"]


def test_health_endpoint_when_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "model_loaded": True,
    }


def test_health_endpoint_when_model_unavailable(client, monkeypatch):
    monkeypatch.setattr(main, "model", None)

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "unavailable",
        "model_loaded": False,
    }


# --------------------------------------------------
# PREDICTION ENDPOINT TESTS
# --------------------------------------------------

def test_valid_prediction_request(client):
    payload = create_valid_payload()

    response = client.post("/predict", json=[payload])

    assert response.status_code == 200

    result = response.json()

    assert len(result) == 1
    assert result[0]["unit_id"] == 1
    assert result[0]["cycle"] == 31
    assert result[0]["predicted_RUL"] == 42.5


def test_multiple_engine_predictions(client):
    payloads = [
        create_valid_payload(unit_id=1, cycle=31),
        create_valid_payload(unit_id=2, cycle=45),
        create_valid_payload(unit_id=3, cycle=60),
    ]

    response = client.post("/predict", json=payloads)

    assert response.status_code == 200

    results = response.json()

    assert len(results) == 3
    assert [item["unit_id"] for item in results] == [1, 2, 3]
    assert all(item["predicted_RUL"] == 42.5 for item in results)


def test_empty_prediction_request(client):
    response = client.post("/predict", json=[])

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "At least one engine observation is required."
    )


def test_prediction_when_model_unavailable(client, monkeypatch):
    monkeypatch.setattr(main, "model", None)

    response = client.post(
        "/predict",
        json=[create_valid_payload()],
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not available."


# --------------------------------------------------
# REQUEST VALIDATION TESTS
# --------------------------------------------------

def test_missing_feature_returns_422(client):
    payload = create_valid_payload()
    payload.pop("sensor_2")

    response = client.post("/predict", json=[payload])

    assert response.status_code == 422


def test_invalid_cycle_returns_422(client):
    payload = create_valid_payload(cycle=0)

    response = client.post("/predict", json=[payload])

    assert response.status_code == 422


def test_non_numeric_feature_returns_422(client):
    payload = create_valid_payload()
    payload["sensor_2"] = "invalid"

    response = client.post("/predict", json=[payload])

    assert response.status_code == 422


# --------------------------------------------------
# ERROR HANDLING TESTS
# --------------------------------------------------

def test_unexpected_prediction_error_returns_500(client, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Unexpected prediction failure")

    monkeypatch.setattr(main, "predict_rul", raise_error)

    response = client.post(
        "/predict",
        json=[create_valid_payload()],
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed."


# --------------------------------------------------
# STRUCTURED LOGGING TESTS
# --------------------------------------------------

def test_successful_prediction_logs_structured_events(client, caplog):
    """Verify successful predictions generate structured log events."""

    caplog.set_level(
        logging.INFO,
        logger="nasa_cmapss_api",
    )

    response = client.post(
        "/predict",
        json=[create_valid_payload()],
    )

    assert response.status_code == 200

    # Extract JSON log records
    log_events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "nasa_cmapss_api"
    ]

    events_by_name = {
        event["event"]: event
        for event in log_events
    }

    # Verify all expected events
    assert "prediction_request_received" in events_by_name
    assert "prediction_generated" in events_by_name
    assert "prediction_request_completed" in events_by_name

    # Verify prediction details
    prediction = events_by_name["prediction_generated"]

    assert prediction["unit_id"] == 1
    assert prediction["cycle"] == 31
    assert prediction["predicted_RUL"] == 42.5

    # Verify request completion details
    completed = events_by_name["prediction_request_completed"]

    assert completed["status"] == "success"
    assert completed["batch_size"] == 1
    assert completed["predictions_generated"] == 1
    assert completed["latency_ms"] >= 0

    # Verify all events share the same request ID
    request_ids = {
        events_by_name[event]["request_id"]
        for event in [
            "prediction_request_received",
            "prediction_generated",
            "prediction_request_completed",
        ]
    }

    assert len(request_ids) == 1
