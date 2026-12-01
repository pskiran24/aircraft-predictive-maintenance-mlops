
"""FastAPI application for NASA C-MAPSS RUL prediction."""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.predict import load_champion_model, predict_rul


# Store the loaded model for reuse across API requests.
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the champion model when the API starts."""
    global model

    model = load_champion_model()
    yield
    model = None


app = FastAPI(
    title="NASA C-MAPSS Predictive Maintenance API",
    description="Predict remaining useful life (RUL) of turbofan engines.",
    version="1.0.0",
    lifespan=lifespan,
)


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


@app.get("/")
def root():
    return {
        "message": "NASA C-MAPSS Predictive Maintenance API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_loaded": model is not None,
    }


@app.post(
    "/predict",
    response_model=list[PredictionResponse],
)
def predict(requests: list[PredictionRequest]):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available.",
        )

    if not requests:
        raise HTTPException(
            status_code=400,
            detail="At least one engine observation is required.",
        )

    try:
        input_df = pd.DataFrame(
            [request.model_dump() for request in requests]
        )

        results = predict_rul(input_df, model=model)

        return results.to_dict(orient="records")

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc
