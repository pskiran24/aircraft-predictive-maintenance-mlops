# ✈️ Aircraft Predictive Maintenance – End-to-End MLOps

An end-to-end predictive maintenance system that estimates the Remaining Useful Life (RUL) of turbofan engines using NASA C-MAPSS degradation data.

This project demonstrates the complete machine learning lifecycle: data engineering, model development, experiment tracking, model deployment, API development, containerization, CI/CD, monitoring, and an interactive dashboard.

<p align="center">

  **Live Demo:** [Streamlit Dashboard](https://nasa-cmapss-dashboard.onrender.com) · [Prediction API](https://nasa-cmapss-api.onrender.com) · [API Documentation](https://nasa-cmapss-api.onrender.com/docs)

</p>

---

## 1. Project Overview

Predictive maintenance aims to estimate when equipment may require maintenance before failure occurs.

This project uses the NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset to predict the Remaining Useful Life of aircraft turbofan engines.

Given an engine's operational settings and sensor measurements, the trained machine learning model estimates the number of remaining operating cycles.

**Key objectives:**

- Develop an XGBoost regression model for RUL prediction.
- Track experiments and manage model versions using MLflow.
- Build a production-style inference API using FastAPI.
- Containerize the application using Docker.
- Automate testing through GitHub Actions.
- Deploy the API and dashboard using Render.
- Monitor prediction requests, model outputs, failures, and API latency.

> This is a research and portfolio project using simulated engine data. Predictions are not intended for actual aircraft maintenance decisions.
<img width="1893" height="845" alt="Screenshot 2026-12-01 212804" src="https://github.com/user-attachments/assets/08f56e5c-7ea2-4a56-a13d-9856a123c5ac" />


## 2. Live Application

| Component | Link |
|---|---|
| Interactive dashboard | https://nasa-cmapss-dashboard.onrender.com |
| Prediction API | https://nasa-cmapss-api.onrender.com |
| Swagger API documentation | https://nasa-cmapss-api.onrender.com/docs |
| API health check | https://nasa-cmapss-api.onrender.com/health |
| Monitoring metrics | https://nasa-cmapss-api.onrender.com/metrics |
| GitHub repository | https://github.com/pskiran24/aircraft-predictive-maintenance-mlops |

**Deployment notes:** Both Render services use the free tier. They may sleep when inactive, so the first request can take longer while a service wakes up.

## 3. System Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS FD001 Dataset] --> B[Data Validation]
    B --> C[Feature Engineering]
    C --> D[XGBoost Training]
    D --> E[Model Evaluation]
    E --> F[MLflow Tracking and Registry]
    F --> G[Champion Model Export]

    G --> H[FastAPI Inference Service]
    H --> I[Prediction Monitoring]
    H --> J[Structured JSON Logging]

    H --> K[Docker Container]
    K --> L[Render Deployment]

    L --> M[Streamlit Dashboard]
    M --> N[Single Engine Prediction]
    M --> O[Batch CSV Prediction]

    P[GitHub Repository] --> Q[GitHub Actions CI]
    Q --> R[Unit Tests]
    Q --> S[Docker Integration Tests]
```

## 4. Dataset

**NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**

This project initially focuses on the FD001 subset.

| Dataset | Observations |
|---|---:|
| Training observations | 20,631 |
| Testing observations | 13,096 |
| Training engines | 100 |
| Testing engines | 100 |
| Input columns | 26 |
| Selected model features | 18 |

The dataset contains:

- Engine unit identifiers
- Operating cycles
- Three operational settings
- Twenty-one sensor measurements

### Remaining Useful Life Calculation

For training data, RUL is calculated as:

`RUL = Maximum engine cycle - Current engine cycle`

For the official test set, the provided `RUL_FD001.txt` file supplies the ground-truth RUL at each engine's final observed cycle.

### Feature Engineering

The preprocessing pipeline:

- Validates the dataset schema.
- Generates RUL labels.
- Removes constant features.
- Selects the 18 model features.
- Validates missing and non-finite values.
- Maintains consistent feature ordering between training and inference.

## 5. Model Development and Evaluation

The final model uses **XGBoost Regressor**.

### Model configuration

| Parameter | Value |
|---|---:|
| Algorithm | XGBoost |
| Estimators | 500 |
| Maximum depth | 3 |
| Learning rate | 0.01 |
| Subsample | 0.7 |
| Minimum child weight | 1 |
| Objective | Regression |

### Validation performance

The model was evaluated using an engine-level training/validation split.

| Metric | Validation result |
|---|---:|
| MAE | 22.5593 cycles |
| RMSE | 29.4338 cycles |
| R² | 0.7990 |
| NASA scoring function | 138,510.2940 |

### Official FD001 test performance

| Metric | Test result |
|---|---:|
| MAE | 17.9636 cycles |
| RMSE | 24.8122 cycles |
| R² | 0.6435 |
| NASA scoring function | 5,472.8716 |

The NASA scoring function penalizes RUL overestimation more heavily than underestimation.

The validation and official test NASA scores are sums over different numbers of predictions (4,070 validation observations versus 100 test engines), so they should not be directly compared.

## 6. MLOps and Experiment Tracking

### MLflow

MLflow is used for:

- Experiment tracking.
- Logging model parameters and evaluation metrics.
- Model artifact management.
- Model registration.
- Model versioning.
- Champion model alias management.

The selected champion model is exported for independent inference deployment.

### Model inference

The inference module:

- Loads the exported champion model.
- Validates the deployment manifest.
- Checks feature ordering.
- Validates numeric and finite input values.
- Generates RUL predictions.
- Clips negative RUL predictions to zero.

## 7. REST API – FastAPI

The FastAPI application exposes endpoints for prediction, health checks, and monitoring.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | API and model health |
| GET | `/metrics` | Prediction monitoring metrics |
| POST | `/predict` | Single or batch RUL predictions |

### Prediction example

```json
[
  {
    "unit_id": 1,
    "cycle": 1,
    "setting_1": -0.0007,
    "setting_2": -0.0004,
    "sensor_2": 641.82,
    "sensor_3": 1589.7,
    "sensor_4": 1400.6,
    "sensor_6": 21.61,
    "sensor_7": 554.36,
    "sensor_8": 2388.06,
    "sensor_9": 9046.19,
    "sensor_11": 47.47,
    "sensor_12": 521.66,
    "sensor_13": 2388.02,
    "sensor_14": 8138.62,
    "sensor_15": 8.4195,
    "sensor_17": 392.0,
    "sensor_20": 39.06,
    "sensor_21": 23.419
  }
]
```

Example response:

```json
[
  {
    "unit_id": 1,
    "cycle": 1,
    "predicted_RUL": 206.0979
  }
]
```

## 8. Prediction Monitoring and Logging

The application includes an in-memory monitoring system and structured JSON logging.

### Tracked metrics

- Total prediction requests.
- Successful prediction requests.
- Failed prediction requests.
- Total engine observations processed.
- Average predicted RUL.
- Minimum predicted RUL.
- Maximum predicted RUL.
- Average prediction request latency.

### Structured logging

Each prediction request generates structured events such as:

- `prediction_request_received`
- `prediction_generated`
- `prediction_request_completed`
- `prediction_request_failed`

Each request is associated with a unique request ID for traceability.

**Monitoring limitation:** Metrics are maintained in memory and reset when the API process restarts. Persistent historical monitoring is not implemented.

## 9. Interactive Dashboard

The Streamlit dashboard communicates with the deployed FastAPI service.

Features include:

- Single-engine RUL prediction.
- Batch predictions using CSV uploads.
- Prediction results and visualizations.
- Downloadable prediction results.
- API connectivity status.
- Project information.

**Live dashboard:** https://nasa-cmapss-dashboard.onrender.com

## 10. Docker and CI/CD

### Docker

The API is containerized using Docker.

The container includes:

- Python runtime.
- API dependencies.
- Inference source code.
- Champion model artifacts.
- Deployment manifest.

Docker Compose supports local API and MLflow services.

### GitHub Actions

The CI pipeline runs automatically on repository pushes.

It includes:

1. Unit tests.
2. Docker API integration tests.

Latest verified test results:

| Test category | Tests passed |
|---|---:|
| API tests | 12 |
| Feature engineering | 10 |
| Inference | 15 |
| Monitoring | 6 |
| Schema | 1 |
| XGBoost model | 3 |
| Docker integration | 3 |
| **Total** | **50 / 50** |

Latest verified GitHub Actions workflow: **Successful**.

## 11. Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | XGBoost, Scikit-learn |
| Explainability | SHAP |
| Experiment tracking | MLflow |
| API development | FastAPI, Pydantic |
| Dashboard | Streamlit |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |
| CI/CD | GitHub Actions |
| Deployment | Render |
| Version control | Git, GitHub |

## 12. Project Structure

```text
aircraft-predictive-maintenance-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── artifacts/
│   └── deployment/
│       ├── champion.json
│       └── manifest.json
│
├── configs/
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── scripts/
│
├── src/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── inference/
│   ├── models/
│   ├── monitoring/
│   ├── pipelines/
│   ├── tracking/
│   ├── training/
│   └── utils/
│
├── tests/
│   ├── integration/
│   └── unit/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-api.txt
├── requirements-dashboard.txt
└── README.md
```

## 13. Local Setup

### Prerequisites

- Python 3.11 recommended.
- Git.
- Docker Desktop (for containerized execution).
- NASA C-MAPSS FD001 dataset.

### Clone repository

```powershell
git clone https://github.com/pskiran24/aircraft-predictive-maintenance-mlops.git

cd aircraft-predictive-maintenance-mlops
```

### Create virtual environment

```powershell
py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Download dataset

```powershell
python scripts/download_data.py
```

### Run unit and integration tests

```powershell
python -m pytest tests/ -v
```

### Run API locally

```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open:

- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Metrics: http://127.0.0.1:8000/metrics

### Run dashboard locally

Install dashboard dependencies:

```powershell
pip install -r requirements-dashboard.txt
```

Run:

```powershell
streamlit run dashboard/app.py
```

## 14. Limitations and Future Improvements

Current limitations:

- The model uses simulated NASA C-MAPSS data rather than live aircraft sensor telemetry.
- Monitoring metrics are in-memory and do not persist across process restarts.
- The deployed free-tier services may experience cold starts.
- Model performance on simulated data does not establish operational aircraft maintenance suitability.

Potential future improvements:

- Persistent monitoring and historical prediction analytics.
- Model drift detection.
- Automated model retraining.
- Additional C-MAPSS subsets (FD002, FD003, FD004).
- Advanced model explainability.
- More comprehensive deployment and observability infrastructure.

## 15. Disclaimer

This project is developed for educational, research, and portfolio demonstration purposes.

NASA C-MAPSS is a simulated turbofan degradation dataset. Predictions must not be used as the basis for real-world aircraft maintenance, safety, or operational decisions.

---

## Author

**Kiran P S**

M.Tech – Data Science

GitHub: https://github.com/pskiran24

Project: [Aircraft Predictive Maintenance – MLOps](https://github.com/pskiran24/aircraft-predictive-maintenance-mlops)
