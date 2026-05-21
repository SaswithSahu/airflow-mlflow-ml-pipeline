from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

from datetime import datetime, timedelta


# =========================================================
# DEFAULT ARGS
# =========================================================
default_args = {
    "owner": "saswith",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}


# =========================================================
# DAG
# =========================================================
with DAG(
    dag_id="ml_pipeline_docker",
    default_args=default_args,
    description="Production ML pipeline using DockerOperator",
    start_date=datetime(2025, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["mlops", "docker", "mlflow"],
) as dag:

    # =====================================================
    # PREPROCESSING
    # =====================================================
    preprocess_task = DockerOperator(
        task_id="preprocess_data",
        image="ml-pipeline:latest",
        command="python -m app.data.preprocessing",
        docker_url="unix://var/run/docker.sock",
        network_mode="mlops-network",
        auto_remove="success",
        mount_tmp_dir=False,
        tty=True,
        mounts=[
            Mount(source="/absolute/path/to/airflow-mlops/data",       target="/app/data",      type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/artifacts",  target="/app/artifacts", type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/logs",       target="/app/logs",      type="bind"),
        ],
        environment={
            "MLFLOW_TRACKING_URI": "http://mlflow:5000"
        },
    )

    # =====================================================
    # FEATURE ENGINEERING
    # =====================================================
    feature_engineering_task = DockerOperator(
        task_id="feature_engineering",
        image="ml-pipeline:latest",
        command="python -m app.data.feature_engineering",
        docker_url="unix://var/run/docker.sock",
        network_mode="mlops-network",
        auto_remove="success",
        mount_tmp_dir=False,
        tty=True,
        mounts=[
            Mount(source="/absolute/path/to/airflow-mlops/data",       target="/app/data",      type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/artifacts",  target="/app/artifacts", type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/logs",       target="/app/logs",      type="bind"),
        ],
        environment={
            "MLFLOW_TRACKING_URI": "http://mlflow:5000"
        },
    )

    # =====================================================
    # TRAINING
    # =====================================================
    train_task = DockerOperator(
        task_id="train_model",
        image="ml-pipeline:latest",
        command="python -m app.model.train",
        docker_url="unix://var/run/docker.sock",
        network_mode="mlops-network",
        auto_remove="success",
        mount_tmp_dir=False,
        tty=True,
        mounts=[
            Mount(source="/absolute/path/to/airflow-mlops/data",       target="/app/data",      type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/artifacts",  target="/app/artifacts", type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/logs",       target="/app/logs",      type="bind"),
        ],
        environment={
            "MLFLOW_TRACKING_URI": "http://mlflow:5000"
        },
    )

    # =====================================================
    # EVALUATION
    # =====================================================
    evaluate_task = DockerOperator(
        task_id="evaluate_model",
        image="ml-pipeline:latest",
        command="python -m app.model.evaluate",
        docker_url="unix://var/run/docker.sock",
        network_mode="mlops-network",
        auto_remove="success",
        mount_tmp_dir=False,
        tty=True,
        mounts=[
            Mount(source="/absolute/path/to/airflow-mlops/data",       target="/app/data",      type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/artifacts",  target="/app/artifacts", type="bind"),
            Mount(source="/absolute/path/to/airflow-mlops/logs",       target="/app/logs",      type="bind"),
        ],
        environment={
            "MLFLOW_TRACKING_URI": "http://mlflow:5000"
        },
    )

    # =====================================================
    # PIPELINE FLOW
    # =====================================================
    (
        preprocess_task
        >> feature_engineering_task
        >> train_task
        >> evaluate_task
    )
