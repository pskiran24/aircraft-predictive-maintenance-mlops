
"""Evaluation metrics for RUL prediction."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_nasa_score(y_true, y_pred):
    """
    Calculate the asymmetric NASA scoring function.

    Positive error = overprediction.
    Negative error = underprediction.
    """
    errors = np.asarray(y_pred) - np.asarray(y_true)

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13) - 1,
        np.exp(errors / 10) - 1,
    )

    return float(np.sum(scores))


def calculate_regression_metrics(y_true, y_pred):
    """Calculate standard regression and NASA metrics."""

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "nasa_score": calculate_nasa_score(y_true, y_pred),
    }
