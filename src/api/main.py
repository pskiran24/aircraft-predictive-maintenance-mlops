
"""FastAPI application for NASA C-MAPSS RUL prediction."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import time
import uuid

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.predict import load_champion_model, predict_rul
from src.monitoring.metrics import prediction_metrics


# =========================================================
# LOGGING CONFIGURATION
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)

logger = logging.getLogger("nasa_cmapss_api")


def log_event(event: str, **details):
    """Write structured JSON logs to stdout."""

    log_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **details,
    }

    logger.info(json.dumps(log_record, default=str))


# =========================================================
# MODEL LIFECYCLE
# =========================================================

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the champion model when the API starts."""

    global model

    try:
        log_event("model_loading_started")

        model = load_champion_model()

        log_event(
            "model_loading_success",
            model_loaded=True,
        )

        yield

    except Exception:
        logger.exception("Model lifecycle failed.")
        raise

    finally:
        model = None
        log_event("model_shutdown", model_loaded=False)


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="NASA C-MAPSS Predictive Maintenance API",
    description="Predict remaining useful life (RUL) of turbofan engines.",
    version="1.0.0",
    lifespan=lifespan,
)


# =========================================================
# REQUEST AND RESPONSE SCHEMAS
# =========================================================

class PredictionRequest(BaseModel):
    """One engine observation."""

    unit_id: int | None = None
    cycle: int = Field(..., ge=1)

    setting_1: float
    setting_2: float

    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float


class PredictionResponse(BaseModel):
    """Predicted remaining useful life."""

    unit_id: int | None = None
    cycle: int
    predicted_RUL: float


# =========================================================
# ROOT ENDPOINT
# =========================================================

@app.get("/")
def root():

    return {
        "message": "NASA C-MAPSS Predictive Maintenance API",
        "version": "1.0.0",
        "status": "running",
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health():

    is_loaded = model is not None

    return {
        "status": "healthy" if is_loaded else "unavailable",
        "model_loaded": is_loaded,
    }


# =========================================================
# MONITORING ENDPOINT
# =========================================================

@app.get("/metrics")
def get_metrics():
    """
    Return aggregate prediction monitoring metrics.

    Metrics are maintained in memory and reset when
    the API process restarts.
    """

    metrics = prediction_metrics.get_metrics()

    return {
        "service": "NASA C-MAPSS Predictive Maintenance API",
        "metrics": metrics,
    }


# =========================================================
# PREDICTION ENDPOINT
# =========================================================

@app.post(
    "/predict",
    response_model=list[PredictionResponse],
)
def predict(requests: list[PredictionRequest]):

    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    batch_size = len(requests)

    log_event(
        "prediction_request_received",
        request_id=request_id,
        batch_size=batch_size,
    )

    if model is None:

        prediction_metrics.record_failure()

        log_event(
            "prediction_request_rejected",
            request_id=request_id,
            reason="model_not_available",
        )

        raise HTTPException(
            status_code=503,
            detail="Model is not available.",
        )

    if not requests:

        prediction_metrics.record_failure()

        log_event(
            "prediction_request_rejected",
            request_id=request_id,
            reason="empty_request",
        )

        raise HTTPException(
            status_code=400,
            detail="At least one engine observation is required.",
        )

    try:

        # Convert request records into a DataFrame.
        input_df = pd.DataFrame(
            [request.model_dump() for request in requests]
        )

        # Run model inference.
        results = predict_rul(input_df, model=model)

        response = results.to_dict(orient="records")

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            3,
        )

        # Update monitoring metrics.
        prediction_metrics.record_success(
            predictions=response,
            latency_ms=latency_ms,
        )

        # Log individual predictions without exposing sensor readings.
        for result in response:

            log_event(
                "prediction_generated",
                request_id=request_id,
                unit_id=result.get("unit_id"),
                cycle=result.get("cycle"),
                predicted_RUL=round(
                    float(result["predicted_RUL"]), 4
                ),
            )

        # Log request-level performance metrics.
        log_event(
            "prediction_request_completed",
            request_id=request_id,
            batch_size=batch_size,
            predictions_generated=len(response),
            latency_ms=latency_ms,
            status="success",
        )

        return response

    except (ValueError, TypeError) as exc:

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            3,
        )

        prediction_metrics.record_failure()

        log_event(
            "prediction_request_failed",
            request_id=request_id,
            batch_size=batch_size,
            latency_ms=latency_ms,
            error_type=type(exc).__name__,
            status="validation_error",
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        latency_ms = round(
            (time.perf_counter() - start_time) * 1000,
            3,
        )

        prediction_metrics.record_failure()

        logger.exception(
            "Unexpected prediction failure. request_id=%s",
            request_id,
        )

        log_event(
            "prediction_request_failed",
            request_id=request_id,
            batch_size=batch_size,
            latency_ms=latency_ms,
            error_type=type(exc).__name__,
            status="internal_error",
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc
