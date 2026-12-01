
"""Train and register the NASA C-MAPSS FD001 XGBoost model."""

import json
import logging
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost

from src.data.loader import load_train_data
from src.features.feature_engineering import prepare_training_data
from src.models.xgboost_model import (
    BEST_PARAMETERS,
    create_xgboost_model,
)
from src.tracking.mlflow_config import (
    configure_mlflow,
    REGISTERED_MODEL_NAME,
)


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
LOG_DIR = PROJECT_ROOT / "logs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# LOGGING CONFIGURATION
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_DIR / "training.log",
            encoding="utf-8",
        ),
    ],
)

logger = logging.getLogger(__name__)


# ==================================================
# TRAINING PIPELINE
# ==================================================

def train_model():
    """
    Train the XGBoost model, save local artifacts,
    log the model to MLflow and register it.
    """

    logger.info("Starting FD001 model training")

    # --------------------------------------------------
    # 1. Configure MLflow
    # --------------------------------------------------

    experiment = configure_mlflow()

    # --------------------------------------------------
    # 2. Load training data
    # --------------------------------------------------

    train_df = load_train_data()

    logger.info(
        "Training data loaded: %s",
        train_df.shape,
    )

    # --------------------------------------------------
    # 3. Feature engineering
    # --------------------------------------------------

    X_train, y_train = prepare_training_data(
        train_df,
        use_rul_cap=False,
    )

    logger.info(
        "Feature matrix: %s",
        X_train.shape,
    )

    logger.info(
        "Target shape: %s",
        y_train.shape,
    )

    # --------------------------------------------------
    # 4. Create XGBoost model
    # --------------------------------------------------

    model = create_xgboost_model()

    logger.info("XGBoost model created")

    logger.info(
        "Parameters: %s",
        BEST_PARAMETERS,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    # --------------------------------------------------
    # 5. Start MLflow run
    # --------------------------------------------------

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=f"FD001_XGBoost_{timestamp}",
    ) as run:

        logger.info(
            "MLflow run started: %s",
            run.info.run_id,
        )

        # --------------------------------------------------
        # 6. Log hyperparameters
        # --------------------------------------------------

        mlflow.log_params(BEST_PARAMETERS)

        mlflow.log_params({
            "dataset": "NASA-CMAPSS-FD001",
            "target": "Original uncapped RUL",
            "feature_count": len(X_train.columns),
            "training_observations": len(X_train),
            "training_engines": int(
                train_df["unit_id"].nunique()
            ),
            "use_rul_cap": False,
        })

        # --------------------------------------------------
        # 7. Log feature information and tags
        # --------------------------------------------------

        mlflow.set_tag(
            "feature_columns",
            json.dumps(X_train.columns.tolist()),
        )

        mlflow.set_tag(
            "model_type",
            "XGBRegressor",
        )

        mlflow.set_tag(
            "dataset_split",
            "Full training dataset",
        )

        # --------------------------------------------------
        # 8. Train model
        # --------------------------------------------------

        logger.info("Starting XGBoost training")

        model.fit(
            X_train,
            y_train,
        )

        logger.info("Model training completed")

        # --------------------------------------------------
        # 9. Save local model
        # --------------------------------------------------

        model_path = (
            MODEL_DIR
            / f"xgboost_fd001_{timestamp}.joblib"
        )

        joblib.dump(
            model,
            model_path,
        )

        logger.info(
            "Local model saved: %s",
            model_path,
        )

        # --------------------------------------------------
        # 10. Save model metadata
        # --------------------------------------------------

        metadata = {
            "dataset": "NASA C-MAPSS FD001",
            "model": "XGBRegressor",
            "target": "Original uncapped RUL",
            "features": X_train.columns.tolist(),
            "feature_count": len(X_train.columns),
            "training_observations": len(X_train),
            "training_engines": int(
                train_df["unit_id"].nunique()
            ),
            "hyperparameters": BEST_PARAMETERS,
            "model_path": str(
                model_path.relative_to(PROJECT_ROOT)
            ),
            "mlflow_run_id": run.info.run_id,
            "registered_model_name": REGISTERED_MODEL_NAME,
        }

        metadata_path = (
            MODEL_DIR
            / f"metadata_{timestamp}.json"
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
            )

        logger.info(
            "Metadata saved: %s",
            metadata_path,
        )

        # --------------------------------------------------
        # 11. Log native XGBoost model to MLflow Registry
        # --------------------------------------------------

        logger.info(
            "Registering model: %s",
            REGISTERED_MODEL_NAME,
        )

        model_info = mlflow.xgboost.log_model(
            xgb_model=model,
            name="model",
            model_format="json",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=X_train.head(5),
            await_registration_for=300,
        )

        logger.info(
            "MLflow model URI: %s",
            model_info.model_uri,
        )

        # --------------------------------------------------
        # 12. Log local artifacts to MLflow
        # --------------------------------------------------

        mlflow.log_artifact(
            str(model_path),
            artifact_path="local_model",
        )

        mlflow.log_artifact(
            str(metadata_path),
            artifact_path="metadata",
        )

        logger.info(
            "Local artifacts logged to MLflow"
        )

        # --------------------------------------------------
        # 13. Finish training run
        # --------------------------------------------------

        logger.info(
            "Training and registration completed"
        )

        logger.info(
            "Training run ID: %s",
            run.info.run_id,
        )

    return model, model_path


# ==================================================
# MAIN ENTRY POINT
# ==================================================

if __name__ == "__main__":
    train_model()
