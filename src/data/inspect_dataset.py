"""Load and perform basic integrity checks on NASA C-MAPSS FD001 files."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

COLUMNS = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def load_fd001(filename: str) -> pd.DataFrame:
    path = RAW / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_data.py"
        )
    df = pd.read_csv(path, sep=r"\s+", header=None)
    # NASA text files can contain trailing whitespace columns.
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(COLUMNS):
        raise ValueError(
            f"{filename}: expected 26 columns, found {df.shape[1]}"
        )
    df.columns = COLUMNS
    return df

def main() -> None:
    train = load_fd001("train_FD001.txt")
    test = load_fd001("test_FD001.txt")
    rul = pd.read_csv(RAW / "RUL_FD001.txt", header=None, names=["RUL"])

    print("TRAIN")
    print(f"Shape: {train.shape}")
    print(f"Engines: {train['unit_id'].nunique()}")
    print(f"Missing values: {int(train.isna().sum().sum())}")
    print(f"Duplicate rows: {int(train.duplicated().sum())}")
    print("\nTEST")
    print(f"Shape: {test.shape}")
    print(f"Engines: {test['unit_id'].nunique()}")
    print(f"RUL rows: {len(rul)}")
    print("\nFirst training rows:")
    print(train.head())

    if test["unit_id"].nunique() != len(rul):
        raise ValueError("Test engine count does not match RUL target row count.")

if __name__ == "__main__":
    main()
