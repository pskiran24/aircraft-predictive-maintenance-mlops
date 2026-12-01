# Aircraft Predictive Maintenance – MLOps

Production-oriented starter project using NASA C-MAPSS turbofan degradation data.

## Quick start (Windows PowerShell)

1. Extract this ZIP.
2. Open the extracted folder in VS Code.
3. Create and activate an environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Download and extract the NASA C-MAPSS dataset:

```powershell
python scripts/download_data.py
```

5. Validate and inspect FD001:

```powershell
python -m src.data.inspect_dataset
```

The downloader saves the original archive and extracted files under `data/raw/`.
The dataset is not bundled in this ZIP; download it from the NASA Prognostics
Center of Excellence repository or the linked public archive.

## Dataset

- NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set
- Start with FD001.
- Training data contains run-to-failure trajectories.
- Test data contains truncated trajectories; `RUL_FD001.txt` contains their
  ground-truth RUL values at the final observed cycle.

## Planned implementation stages

1. Data validation and exploratory analysis
2. RUL label generation and feature engineering
3. Baseline models and evaluation
4. MLflow experiment tracking
5. ZenML pipeline orchestration
6. FastAPI inference service
7. Docker and CI
8. Monitoring and dashboard
9. AWS deployment

## Important

This is a starter scaffold, not a validated aircraft maintenance system.
C-MAPSS is simulated data and project predictions are for demonstration and
research only, not operational maintenance decisions.
