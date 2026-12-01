
"""Evaluate FD001 model with MLflow lineage and reproducibility tracking."""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from src.data.loader import load_test_data, load_test_rul
from src.evaluation.metrics import calculate_regression_metrics
from src.features.feature_engineering import prepare_test_data
from src.tracking.mlflow_config import configure_mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
EVALUATION_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def calculate_file_hash(file_path: Path) -> str:
    """Calculate SHA-256 checksum of a model file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_latest_model():
    """Load the latest model and its matching metadata."""

    model_files = sorted(
        MODEL_DIR.glob("xgboost_fd001_*.joblib"),
        key=lambda path: path.stat().st_mtime,
    )

    if not model_files:
        raise FileNotFoundError(
            f"No trained models found in {MODEL_DIR}"
        )

    model_path = model_files[-1]

    # Find metadata generated with this exact model.
    timestamp = model_path.stem.replace(
        "xgboost_fd001_", ""
    )

    metadata_path = MODEL_DIR / f"metadata_{timestamp}.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found for model: {model_path.name}"
        )

    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    model = joblib.load(model_path)

    logger.info("Model loaded: %s", model_path.name)
    logger.info("Metadata loaded: %s", metadata_path.name)

    return model, model_path, metadata


def evaluate_model():

    logger.info("Starting FD001 model evaluation")

    experiment = configure_mlflow()

    # 1. Load model and matching metadata.
    model, model_path, metadata = load_latest_model()

    # 2. Load official test data.
    test_df = load_test_data()
    test_rul = load_test_rul()

    logger.info("Test dataset: %s", test_df.shape)

    # 3. Prepare test features.
    X_test, y_test = prepare_test_data(
        test_df,
        test_rul,
    )

    # 4. Verify feature consistency.
    expected_features = metadata["features"]
    actual_features = X_test.columns.tolist()

    if expected_features != actual_features:
        raise ValueError(
            "Feature mismatch between training and evaluation."
        )

    logger.info("Feature consistency verified")

    # 5. Generate predictions.
    predictions = model.predict(X_test)

    # 6. Calculate metrics.
    metrics = calculate_regression_metrics(
        y_test.to_numpy(),
        predictions,
    )

    # 7. Calculate model checksum.
    model_hash = calculate_file_hash(model_path)

    # 8. Create prediction results.
    results = pd.DataFrame({
        "unit_id": y_test.index,
        "actual_RUL": y_test.to_numpy(),
        "predicted_RUL": predictions,
    })

    results["error"] = (
        results["predicted_RUL"] - results["actual_RUL"]
    )

    results["absolute_error"] = results["error"].abs()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    predictions_path = (
        EVALUATION_DIR / f"predictions_fd001_{timestamp}.csv"
    )

    metrics_path = (
        EVALUATION_DIR / f"metrics_fd001_{timestamp}.json"
    )

    results.to_csv(predictions_path, index=False)

    # 9. Create evaluation report.
    evaluation_report = {
        "dataset": "NASA C-MAPSS FD001",
        "model": "XGBRegressor",
        "model_path": str(
            model_path.relative_to(PROJECT_ROOT)
        ),
        "model_sha256": model_hash,
        "training_run_id": metadata.get("mlflow_run_id"),
        "evaluation_timestamp": timestamp,
        "test_engines": len(results),
        "features": actual_features,
        "metrics": metrics,
    }

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            evaluation_report,
            file,
            indent=4,
        )

    # 10. Track evaluation in MLflow.
    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=f"FD001_Evaluation_{timestamp}",
    ) as run:

        # Log metrics.
        mlflow.log_metrics(metrics)

        # Log parameters.
        mlflow.log_params({
            "dataset": "NASA-CMAPSS-FD001",
            "model_type": "XGBRegressor",
            "evaluation_engines": len(results),
            "feature_count": len(actual_features),
        })

        # Record model lineage.
        mlflow.set_tags({
            "run_type": "evaluation",
            "model_file": model_path.name,
            "model_sha256": model_hash,
            "training_run_id": metadata.get(
                "mlflow_run_id", "unknown"
            ),
        })

        # Log evaluation artifacts.
        mlflow.log_artifact(
            str(predictions_path),
            artifact_path="evaluation",
        )

        mlflow.log_artifact(
            str(metrics_path),
            artifact_path="evaluation",
        )

        logger.info("MLflow evaluation run: %s", run.info.run_id)

    logger.info("Evaluation completed successfully")

    print("\nMODEL LINEAGE")
    print("Training run ID:", metadata.get("mlflow_run_id"))
    print("Model file:", model_path.name)
    print("Model SHA-256:", model_hash)

    print("\nEVALUATION METRICS")

    for name, value in metrics.items():
        print(f"{name.upper():15}: {value:.4f}")

    return metrics, results


if __name__ == "__main__":
    evaluate_model()
