from xgboost import XGBRegressor

from src.models.xgboost_model import (
    BEST_PARAMETERS,
    create_xgboost_model,
)


def test_model_factory_returns_xgboost():
    model = create_xgboost_model()

    assert isinstance(model, XGBRegressor)


def test_model_uses_best_parameters():
    model = create_xgboost_model()

    params = model.get_params()

    for name, expected_value in BEST_PARAMETERS.items():
        assert params[name] == expected_value


def test_model_objective():
    model = create_xgboost_model()

    assert model.get_params()["objective"] == "reg:squarederror"