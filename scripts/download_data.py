"""Download and extract the public NASA C-MAPSS archive (Windows/macOS/Linux)."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTER_ZIP = RAW / "CMAPSS_outer.zip"
OUTER_DIR = RAW / "outer"
EXTRACT_DIR = RAW / "CMAPSSData"
URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)

def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not OUTER_ZIP.exists():
        print(f"Downloading dataset archive to {OUTER_ZIP}")
        urlretrieve(URL, OUTER_ZIP)
    else:
        print(f"Using existing archive: {OUTER_ZIP}")

    OUTER_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUTER_ZIP) as zf:
        zf.extractall(OUTER_DIR)

    inner_archives = list(OUTER_DIR.rglob("CMAPSSData.zip"))
    if inner_archives:
        with ZipFile(inner_archives[0]) as zf:
            zf.extractall(EXTRACT_DIR)
        source_root = EXTRACT_DIR
    else:
        # Some mirrors may provide the data files directly in the outer archive.
        source_root = OUTER_DIR

    required = [
        "train_FD001.txt",
        "test_FD001.txt",
        "RUL_FD001.txt",
    ]
    for filename in required:
        matches = list(source_root.rglob(filename))
        if not matches:
            raise FileNotFoundError(
                f"{filename} was not found after extraction. "
                "Inspect the archive structure and README."
            )
        shutil.copy2(matches[0], RAW / filename)

    readmes = list(source_root.rglob("readme.txt"))
    if readmes:
        shutil.copy2(readmes[0], RAW / "readme.txt")

    print("FD001 files are ready in data/raw/")
    for filename in required:
        print(f" - {filename}: {(RAW / filename).stat().st_size:,} bytes")

if __name__ == "__main__":
    main()
