
import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.monitoring.metrics import PredictionMetrics, prediction_metrics


@pytest.fixture
def metrics():
    """Provide a clean metrics collector for each test."""
    collector = PredictionMetrics()
    return collector


@pytest.fixture
def api_client(monkeypatch):
    """Create an API client with an available mock model."""
    class MockModel:
        def predict(self, features):
            return [42.5] * len(features)

    monkeypatch.setattr(main, "model", MockModel())
    prediction_metrics.reset()

    with TestClient(main.app) as client:
        yield client

    prediction_metrics.reset()


def test_initial_metrics_are_zero(metrics):
    """Verify metrics start with zero counts."""
    result = metrics.get_metrics()

    assert result["total_requests"] == 0
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 0
    assert result["total_engines"] == 0
    assert result["average_predicted_rul"] == 0.0
    assert result["minimum_predicted_rul"] is None
    assert result["maximum_predicted_rul"] is None
    assert result["average_latency_ms"] == 0.0


def test_record_success_updates_metrics(metrics):
    """Verify successful predictions update aggregate metrics."""
    predictions = [
        {"predicted_RUL": 100.0},
        {"predicted_RUL": 200.0},
    ]

    metrics.record_success(predictions, latency_ms=20.0)

    result = metrics.get_metrics()

    assert result["total_requests"] == 1
    assert result["successful_requests"] == 1
    assert result["failed_requests"] == 0
    assert result["total_engines"] == 2
    assert result["average_predicted_rul"] == 150.0
    assert result["minimum_predicted_rul"] == 100.0
    assert result["maximum_predicted_rul"] == 200.0
    assert result["average_latency_ms"] == 20.0


def test_record_failure_updates_metrics(metrics):
    """Verify failed requests are counted."""
    metrics.record_failure()

    result = metrics.get_metrics()

    assert result["total_requests"] == 1
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 1
    assert result["total_engines"] == 0


def test_multiple_requests_update_averages(metrics):
    """Verify averages are calculated across requests."""
    metrics.record_success(
        [{"predicted_RUL": 100.0}],
        latency_ms=10.0,
    )

    metrics.record_success(
        [
            {"predicted_RUL": 200.0},
            {"predicted_RUL": 300.0},
        ],
        latency_ms=20.0,
    )

    metrics.record_failure()

    result = metrics.get_metrics()

    assert result["total_requests"] == 3
    assert result["successful_requests"] == 2
    assert result["failed_requests"] == 1
    assert result["total_engines"] == 3
    assert result["average_predicted_rul"] == 200.0
    assert result["minimum_predicted_rul"] == 100.0
    assert result["maximum_predicted_rul"] == 300.0
    assert result["average_latency_ms"] == 15.0


def test_metrics_reset(metrics):
    """Verify metrics can be reset."""
    metrics.record_success(
        [{"predicted_RUL": 100.0}],
        latency_ms=10.0,
    )

    metrics.reset()

    result = metrics.get_metrics()

    assert result["total_requests"] == 0
    assert result["successful_requests"] == 0
    assert result["failed_requests"] == 0
    assert result["total_engines"] == 0


def test_metrics_endpoint_returns_current_metrics(api_client):
    """Verify the API exposes monitoring metrics."""
    response = api_client.get("/metrics")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == (
        "NASA C-MAPSS Predictive Maintenance API"
    )

    assert "metrics" in data
    assert data["metrics"]["total_requests"] == 0
    assert data["metrics"]["successful_requests"] == 0
    assert data["metrics"]["failed_requests"] == 0
