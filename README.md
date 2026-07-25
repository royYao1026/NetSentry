# NetSentry

## IoT Network Flow Anomaly Detection System

NetSentry is an end-to-end machine learning based cybersecurity monitoring system designed to detect anomalous behaviors in IoT network traffic.

The project simulates a real-world network security monitoring pipeline:

Network Traffic
→ Feature Extraction
→ Machine Learning Detection
→ Real-time Inference
→ Data Drift Monitoring
→ Alert Dashboard


## Objectives

- Detect abnormal IoT network communication patterns
- Build scalable ML inference pipeline
- Monitor model performance under changing traffic distributions
- Deploy a lightweight cybersecurity monitoring system


## Architecture


IoT Traffic Dataset
|
v
Data Processing Pipeline
|
v
Feature Engineering
|
v
ML Detection Model
|
v
Streaming Inference API
|
v
Dashboard & Monitoring



## Tech Stack

### Machine Learning
- Python
- Scikit-learn
- XGBoost
- PyTorch

### Data Engineering
- Pandas
- Kafka
- Docker

### Backend
- FastAPI

### Monitoring
- MLflow
- Evidently AI


## Getting Started

Install dependencies:

    pip install -r requirements.txt

Place the CICIoT2023 `Merged*.csv` files in `data/raw/CICIoT2023/`, then
build the working sample:

    python -m src.preprocessing.create_sample

Inspect the cleaned splits:

    python -m src.preprocessing.preprocess

`src` is a package, so run these modules with `python -m` from the
project root rather than as standalone script paths.


## Notebooks

| Notebook | Contents |
| --- | --- |
| `01_data_exploration.ipynb` | Class distribution, dtypes, missing values, duplicates |
| `02_baseline_models.ipynb` | Majority-class floor, logistic regression, random forest, XGBoost, threshold selection, held-out test evaluation |

Running `02_baseline_models.ipynb` writes the selected model, its fitted
feature pipeline and a metadata JSON to `artifacts/`.

The metadata JSON and `feature_pipeline.joblib` are tracked, so the
transform a clone needs to reproduce inference is available without
re-running the notebook. The trained model itself is gitignored at
roughly 58 MB; regenerate it by running the notebook.

`feature_pipeline.joblib` is a pickle produced by the versions in
`requirements.txt`. It does not regenerate itself: change
`build_feature_pipeline` and the tracked artefact goes stale until the
notebook is re-run.


## Data Handling Notes

The raw dataset is roughly 8.7 GB and does not fit comfortably in
memory. `src/preprocessing/load_data.py` reads features as float32 and
labels as a categorical, and exposes `iter_ciciot_chunks` for streaming
passes. Use `load_ciciot_data(..., max_files=N)` to bound an in-memory
load.

Imputation and scaling live in the pipeline returned by
`build_feature_pipeline`, which is fitted on the training split only.
`prepare_binary_data` returns the fitted pipeline alongside the splits;
persist it with the trained model so the inference API transforms live
traffic exactly as the training data was transformed.


## Project Status

🚧 Under Development