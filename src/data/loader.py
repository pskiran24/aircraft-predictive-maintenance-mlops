
from pathlib import Path

import pandas as pd

from src.data.schema import ALL_COLUMNS

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw dataset directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_train_data(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """
    Load the NASA C-MAPSS FD001 training dataset.

    Returns:
        pd.DataFrame: Training data with 26 named columns.
    """
    file_path = data_dir / "train_FD001.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    )

    df = df.dropna(axis=1, how="all")
    df.columns = ALL_COLUMNS

    return df


def load_test_data(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """
    Load the NASA C-MAPSS FD001 test dataset.

    Returns:
        pd.DataFrame: Test data with 26 named columns.
    """
    file_path = data_dir / "test_FD001.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    )

    df = df.dropna(axis=1, how="all")
    df.columns = ALL_COLUMNS

    return df


def load_test_rul(data_dir: Path = RAW_DATA_DIR) -> pd.Series:
    """
    Load official RUL labels for the FD001 test engines.

    Returns:
        pd.Series: Official remaining useful life values.
    """
    file_path = data_dir / "RUL_FD001.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Test RUL file not found: {file_path}"
        )

    rul_df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    return rul_df["RUL"]


def validate_dataset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul: pd.Series
) -> None:
    """
    Validate the loaded datasets.
    """

    assert train_df.shape[1] == 26, (
        "Training dataset must have 26 columns"
    )

    assert test_df.shape[1] == 26, (
        "Test dataset must have 26 columns"
    )

    assert train_df["unit_id"].nunique() == 100, (
        "Expected 100 training engines"
    )

    assert test_df["unit_id"].nunique() == 100, (
        "Expected 100 test engines"
    )

    assert len(test_rul) == 100, (
        "Expected 100 official test RUL labels"
    )

    assert train_df.isnull().sum().sum() == 0, (
        "Training data contains missing values"
    )

    assert test_df.isnull().sum().sum() == 0, (
        "Test data contains missing values"
    )

    print("Dataset validation successful!")
