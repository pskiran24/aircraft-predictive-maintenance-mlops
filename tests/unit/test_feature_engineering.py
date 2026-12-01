
import pandas as pd
import pytest

from src.features.feature_engineering import (
    MODEL_FEATURES,
    add_rul_labels,
    cap_rul,
    prepare_training_data,
    select_model_features,
)


def create_sample_dataframe():
    """Create a small synthetic dataset for unit testing."""

    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
    })

    # Add synthetic sensor and operating-condition values.
    for feature in MODEL_FEATURES:
        if feature not in df.columns:
            df[feature] = [float(i + 1) for i in range(len(df))]

    return df


def test_model_has_18_features():
    assert len(MODEL_FEATURES) == 18
    assert len(set(MODEL_FEATURES)) == 18


def test_rul_label_generation():
    df = pd.DataFrame({
        "unit_id": [1, 1, 1, 2, 2],
        "cycle": [1, 2, 3, 1, 2],
    })

    result = add_rul_labels(df)

    assert result["RUL"].tolist() == [2, 1, 0, 1, 0]


def test_rul_capping():
    rul = pd.Series([10, 100, 150, 200])

    result = cap_rul(rul, cap=125)

    assert result.tolist() == [10, 100, 125, 125]


def test_invalid_rul_cap_raises_error():
    rul = pd.Series([10, 20, 30])

    with pytest.raises(ValueError):
        cap_rul(rul, cap=0)


def test_feature_selection():
    df = create_sample_dataframe()

    features = select_model_features(df)

    assert features.shape == (5, 18)
    assert features.columns.tolist() == MODEL_FEATURES


def test_training_data_preparation():
    df = create_sample_dataframe()

    X, y = prepare_training_data(df)

    assert X.shape == (5, 18)
    assert len(y) == 5
    assert y.tolist() == [2, 1, 0, 1, 0]


def test_training_data_with_rul_cap():
    df = create_sample_dataframe()

    X, y = prepare_training_data(df, use_rul_cap=True)

    assert X.shape == (5, 18)
    assert y.tolist() == [2, 1, 0, 1, 0]


def test_missing_features_raise_error():
    df = pd.DataFrame({"cycle": [1]})

    with pytest.raises(ValueError):
        select_model_features(df)


def test_missing_identifier_columns_raise_error():
    df = pd.DataFrame({"cycle": [1, 2, 3]})

    with pytest.raises(ValueError):
        add_rul_labels(df)


def test_null_features_raise_error():
    df = create_sample_dataframe()
    df.loc[0, "sensor_2"] = None

    with pytest.raises(ValueError):
        select_model_features(df)
