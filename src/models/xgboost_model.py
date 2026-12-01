
"""XGBoost model configuration and factory."""

from xgboost import XGBRegressor


# Best hyperparameters obtained from our tuning experiment
BEST_PARAMETERS = {
    "subsample": 0.7,
    "reg_lambda": 1.0,
    "n_estimators": 500,
    "min_child_weight": 1,
    "max_depth": 3,
    "learning_rate": 0.01,
    "gamma": 0,
    "colsample_bytree": 1.0,
}


def create_xgboost_model(
    random_state: int = 42,
) -> XGBRegressor:
    """
    Create the tuned XGBoost regression model.
    """

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=-1,
        **BEST_PARAMETERS,
    )

    return model
