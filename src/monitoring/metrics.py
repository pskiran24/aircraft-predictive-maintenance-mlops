
import threading
from typing import Any


class PredictionMetrics:
    """
    Thread-safe collector for API prediction metrics.

    Tracks request counts, engine predictions, predicted RUL
    statistics, failures, and request latency.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """Reset all collected metrics."""
        with getattr(self, "_lock", threading.Lock()):
            self.total_requests = 0
            self.successful_requests = 0
            self.failed_requests = 0
            self.total_engines = 0

            self.total_predicted_rul = 0.0
            self.min_predicted_rul = None
            self.max_predicted_rul = None

            self.total_latency_ms = 0.0
            self.latency_samples = 0

    def record_success(
        self,
        predictions: list[dict[str, Any]],
        latency_ms: float,
    ):
        """Record a successful prediction request."""
        rul_values = [
            float(item["predicted_RUL"])
            for item in predictions
        ]

        with self._lock:
            self.total_requests += 1
            self.successful_requests += 1
            self.total_engines += len(rul_values)

            self.total_predicted_rul += sum(rul_values)

            if rul_values:
                batch_min = min(rul_values)
                batch_max = max(rul_values)

                self.min_predicted_rul = (
                    batch_min
                    if self.min_predicted_rul is None
                    else min(self.min_predicted_rul, batch_min)
                )

                self.max_predicted_rul = (
                    batch_max
                    if self.max_predicted_rul is None
                    else max(self.max_predicted_rul, batch_max)
                )

            self.total_latency_ms += float(latency_ms)
            self.latency_samples += 1

    def record_failure(self):
        """Record a failed prediction request."""
        with self._lock:
            self.total_requests += 1
            self.failed_requests += 1

    def get_metrics(self) -> dict[str, Any]:
        """Return a snapshot of the collected metrics."""
        with self._lock:
            average_rul = (
                self.total_predicted_rul / self.total_engines
                if self.total_engines
                else 0.0
            )

            average_latency = (
                self.total_latency_ms / self.latency_samples
                if self.latency_samples
                else 0.0
            )

            return {
                "total_requests": self.total_requests,
                "successful_requests": self.successful_requests,
                "failed_requests": self.failed_requests,
                "total_engines": self.total_engines,
                "average_predicted_rul": round(average_rul, 2),
                "minimum_predicted_rul": self.min_predicted_rul,
                "maximum_predicted_rul": self.max_predicted_rul,
                "average_latency_ms": round(average_latency, 2),
            }


# Shared metrics collector for the API process.
prediction_metrics = PredictionMetrics()
