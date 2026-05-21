# Mental Health Depression Prediction — MLOps Pipeline

End-to-end machine learning pipeline that predicts depression in adolescents (ages 13–19) based on social media usage and behavioral factors. Built with a production-grade MLOps stack: **Airflow, MLflow, DVC, Optuna, Docker**.

---

## Architecture

```text
Airflow DAG
  |
  |── DockerOperator ──► [ Preprocess ]
  |── DockerOperator ──► [ Feature Engineering ]
  |── DockerOperator ──► [ Train (Optuna HPO) ] ◄──► MLflow Tracking
  |── DockerOperator ──► [ Evaluate ]           ◄──► MLflow Artifacts
  |
  └── All tasks run on shared Docker network (mlops-network)
```

```text
┌──────────────────────┐     ┌──────────────────────┐     ┌──────────────────────┐     ┌─────────────────┐
│  1. Preprocess        │────►│  2. Feature Engineer  │────►│  3. Train (Optuna)   │────►│  4. Evaluate    │
│  Download + Clean     │     │  Encode + Split       │     │  4 Models x 20 Trial │     │  Metrics + Logs │
└──────────────────────┘     └──────────────────────┘     └──────────────────────┘     └─────────────────┘
        │                             │                             │                           │
    data/raw/                 data/feature_engineered/        MLflow Registry            artifacts/
```

---

## Project Structure

```text
airflow-mlops/
├── app/
│   ├── config/
│   │   └── settings.py              # Centralized configuration
│   ├── core/
│   │   └── logger.py                # Structured logging
│   ├── data/
│   │   ├── preprocessing.py         # Download + clean raw data
│   │   └── feature_engineering.py   # Encoding + stratified split
│   └── model/
│       ├── train.py                 # Optuna HPO + MLflow registry
│       └── evaluate.py              # Metrics + artifact generation
├── dags/
│   └── ml_pipeline_dag.py           # Airflow DAG — copy into your Airflow dags/ folder
├── data/
│   ├── raw/                         # Raw CSV (DVC-tracked)
│   ├── preprocessed/                # Cleaned CSV (DVC-tracked)
│   └── feature_engineered/          # Train/test splits
├── artifacts/                       # Classification report, confusion matrix
├── logs/                            # Per-module log files
├── Dockerfile                       # Pipeline container image
├── docker-compose.yml               # MLflow service + shared Docker network
├── requirements.txt                 # Python dependencies
├── .env                             # Environment variables
├── .dockerignore                    # Docker build exclusions
└── .dvc/                            # DVC configuration
```

---

## Tech Stack

| Tool             | Role                                                            |
| ---------------- | --------------------------------------------------------------- |
| **Airflow**      | DAG-based workflow orchestration (DockerOperator per stage)     |
| **MLflow**       | Experiment tracking, model registry, artifact storage           |
| **DVC**          | Data version control for raw and preprocessed datasets          |
| **Optuna**       | Hyperparameter optimization (20 trials across 4 model types)    |
| **Docker**       | Containerized pipeline stages + MLflow server                   |
| **scikit-learn** | ML models (DecisionTree, RandomForest, LogisticRegression, SVM) |

---

## Pipeline Stages

### 1. Preprocessing

- Downloads dataset from Google Drive via `gdown`
- Removes missing values and duplicate rows
- Output: `data/preprocessed/dataset_preprocessed.csv`

### 2. Feature Engineering

- **Stratified** train/test split (80/20) to preserve class distribution
- One-Hot Encoding: `gender`, `platform_usage`
- Ordinal Encoding: `social_interaction_level` (low/medium/high)
- Numeric features passed through unchanged
- Output: `data/feature_engineered/` (train/test features + labels)

### 3. Model Training

- Optuna searches across 4 model families with `class_weight="balanced"`:
  - Decision Tree (`max_depth`, `min_samples_split`)
  - Random Forest (`n_estimators`, `max_depth`)
  - Logistic Regression (`C`)
  - SVM (`C`, `kernel`)
- Optimization metric: **F1-macro** (handles class imbalance)
- Best model registered in MLflow with `staging` alias
- Each trial logged as a nested MLflow run

### 4. Evaluation

- Loads best model from MLflow Model Registry
- Generates: accuracy, precision, recall, F1-score, ROC-AUC
- Saves confusion matrix plot and classification report
- All metrics and artifacts logged to MLflow

---

## Setup

### Prerequisites

- Docker and Docker Compose
- Apache Airflow with `apache-airflow-providers-docker` installed
- The `ml-pipeline:latest` Docker image built from this repo

### Step 1 — Clone and build the Docker image

```bash
git clone <repo-url>
cd airflow-mlops
docker compose build
```

### Step 2 — Start the MLflow server

```bash
docker compose up mlflow -d
```

MLflow UI available at: `http://localhost:5000`

> This also creates the shared `mlops-network` that Airflow DockerOperator tasks will join.

### Step 3 — Add the DAG to Airflow

Copy the DAG file into your Airflow `dags/` folder:

```bash
cp dags/ml_pipeline_dag.py /path/to/your/airflow/dags/
```

Then open `ml_pipeline_dag.py` and update the mount source paths to match your local machine:

```python
# Replace this in all 4 tasks:
Mount(source="/absolute/path/to/airflow-mlops/data",      target="/app/data",      type="bind"),
Mount(source="/absolute/path/to/airflow-mlops/artifacts", target="/app/artifacts", type="bind"),
Mount(source="/absolute/path/to/airflow-mlops/logs",      target="/app/logs",      type="bind"),
```

### Step 4 — Trigger the pipeline from Airflow UI

1. Open Airflow UI at `http://localhost:8080`
2. Find the DAG named **`ml_pipeline_docker`**
3. Toggle it **On**
4. Click **Trigger DAG**

The pipeline will execute the 4 stages in order:

```text
preprocess_data → feature_engineering → train_model → evaluate_model
```

Each stage runs as an isolated Docker container on the shared `mlops-network` and communicates with MLflow at `http://mlflow:5000`.

---

## Configuration

Environment variables (`.env`):

| Variable                  | Default                  | Description                   |
| ------------------------- | ------------------------ | ----------------------------- |
| `MLFLOW_TRACKING_URI`     | `http://mlflow:5000`     | MLflow server endpoint        |
| `MLFLOW_EXPERIMENT_NAME`  | `mlops_experiment`       | MLflow experiment name        |

---

## Dataset

- **Source**: Social media mental health survey (Google Drive)
- **Records**: ~1,200 adolescents (ages 13–19)
- **Features**: 13 (demographic, behavioral, social media usage)
- **Target**: `depression_label` (0 = no depression, 1 = depression)
- **Class distribution**: Imbalanced (~97% negative, ~3% positive)

Key features: `daily_social_media_hours`, `sleep_hours`, `screen_time_before_sleep`, `academic_performance`, `stress_level`, `anxiety_level`, `addiction_level`, `physical_activity`, `social_interaction_level`

---

## Handling Class Imbalance

The dataset is heavily imbalanced. The pipeline addresses this with:

1. **Stratified splits** — both in feature engineering and training validation to preserve class ratios
2. **`class_weight="balanced"`** — applied to all 4 model types, automatically upweights the minority class
3. **F1-macro as optimization metric** — treats both classes equally regardless of support, unlike accuracy which is dominated by the majority class
