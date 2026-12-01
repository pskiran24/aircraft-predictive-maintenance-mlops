
"""Feature engineering for NASA C-MAPSS FD001."""

import pandas as pd


# Features selected during the earlier model development.
MODEL_FEATURES = [
    "cycle",
    "setting_1",
    "setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

RUL_CAP = 125


def add_rul_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Remaining Useful Life (RUL) for every training observation.

    RUL = Maximum cycle of engine - Current cycle
    """

    required_columns = {"unit_id", "cycle"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    result = df.copy()

    max_cycles = (
        result.groupby("unit_id")["cycle"]
        .transform("max")
    )

    result["RUL"] = max_cycles - result["cycle"]

    return result


def cap_rul(
    rul: pd.Series,
    cap: int = RUL_CAP,
) -> pd.Series:
    """
    Cap RUL values at a specified maximum.

    This function is available for experiments.
    The primary model uses uncapped RUL.
    """

    if cap <= 0:
        raise ValueError("RUL cap must be greater than zero.")

    return rul.clip(upper=cap)


def select_model_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select the 18 features used by the XGBoost model.
    """

    missing = set(MODEL_FEATURES) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    features = df.loc[:, MODEL_FEATURES].copy()

    if features.isnull().any().any():
        raise ValueError(
            "Feature matrix contains missing values."
        )

    return features


def prepare_training_data(
    df: pd.DataFrame,
    use_rul_cap: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare the complete training dataset.

    Returns:
        X: Training features.
        y: Training RUL labels.
    """

    labelled_df = add_rul_labels(df)

    if use_rul_cap:
        labelled_df["RUL"] = cap_rul(
            labelled_df["RUL"]
        )

    X = select_model_features(labelled_df)

    y = labelled_df["RUL"].copy()

    return X, y


def prepare_test_data(
    test_df: pd.DataFrame,
    test_rul: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare the official C-MAPSS test dataset.

    The test dataset contains incomplete engine histories.
    We select the final observed cycle for each engine.

    The corresponding actual RUL values are provided
    separately in RUL_FD001.txt.

    Returns:
        X_test: One feature row per test engine.
        y_test: Actual RUL for each test engine.
    """

    required_columns = {"unit_id", "cycle"}
    missing = required_columns - set(test_df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if test_rul.isnull().any():
        raise ValueError(
            "Test RUL labels contain missing values."
        )

    # Sort by engine ID and observed cycle.
    sorted_df = test_df.sort_values(
        ["unit_id", "cycle"]
    )

    # Select the final observed cycle of every engine.
    last_cycles = (
        sorted_df.groupby("unit_id", sort=True)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # Check that every test engine has one RUL label.
    if len(last_cycles) != len(test_rul):
        raise ValueError(
            f"Number of test engines ({len(last_cycles)}) "
            f"does not match number of RUL labels "
            f"({len(test_rul)})."
        )

    # Select exactly the same features used during training.
    X_test = select_model_features(last_cycles)

    # Associate actual RUL values with engine IDs.
    y_test = pd.Series(
        test_rul.to_numpy(),
        index=last_cycles["unit_id"].to_numpy(),
        name="RUL",
    )

    return X_test, y_test
