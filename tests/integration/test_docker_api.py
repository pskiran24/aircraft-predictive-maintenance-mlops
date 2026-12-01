
"""Integration tests for the Dockerized NASA C-MAPSS API."""

import requests

from src.data.loader import load_test_data
from src.features.feature_engineering import MODEL_FEATURES


BASE_URL = "http://127.0.0.1:8001"
HEALTH_ENDPOINT = f"{BASE_URL}/health"
PREDICT_ENDPOINT = f"{BASE_URL}/predict"


def test_docker_api_health():
    """Verify that the Dockerized API is healthy and its model is loaded."""

    response = requests.get(HEALTH_ENDPOINT, timeout=10)

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "healthy"
    assert result["model_loaded"] is True


def test_docker_api_prediction():
    """Send a real FD001 test-engine observation to the Docker API."""

    test_df = load_test_data()

    # Select the final observed cycle for the first test engine.
    engine_data = (
        test_df[test_df["unit_id"] == 1]
        .sort_values("cycle")
        .tail(1)
    )

    assert len(engine_data) == 1

    # Build the request using the exact model feature order.
    payload = {
        "unit_id": int(engine_data.iloc[0]["unit_id"]),
        **{
            feature: float(engine_data.iloc[0][feature])
            for feature in MODEL_FEATURES
        },
    }

    response = requests.post(
        PREDICT_ENDPOINT,
        json=[payload],
        timeout=30,
    )

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result, list)
    assert len(result) == 1

    prediction = result[0]

    assert prediction["unit_id"] == 1
    assert prediction["predicted_RUL"] >= 0

    print("\nDocker API Integration Test")
    print("=" * 40)
    print(f"Engine ID: {prediction['unit_id']}")
    print(f"Cycle: {prediction['cycle']}")
    print(f"Predicted RUL: {prediction['predicted_RUL']}")


def test_docker_api_multiple_engines():
    """Verify that the Docker API accepts multiple engine observations."""

    test_df = load_test_data()

    payload = []

    for unit_id in [1, 2, 3]:
        engine_data = (
            test_df[test_df["unit_id"] == unit_id]
            .sort_values("cycle")
            .tail(1)
        )

        row = engine_data.iloc[0]

        payload.append({
            "unit_id": int(row["unit_id"]),
            **{
                feature: float(row[feature])
                for feature in MODEL_FEATURES
            },
        })

    response = requests.post(
        PREDICT_ENDPOINT,
        json=payload,
        timeout=30,
    )

    assert response.status_code == 200

    predictions = response.json()

    assert len(predictions) == 3

    for prediction in predictions:
        assert prediction["predicted_RUL"] >= 0

    print("\nMultiple Engine Integration Test")
    print("=" * 40)

    for prediction in predictions:
        print(
            f"Engine {prediction['unit_id']}: "
            f"{prediction['predicted_RUL']:.2f} cycles"
        )
