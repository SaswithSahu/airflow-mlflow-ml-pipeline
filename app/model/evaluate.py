from app.core.logger import get_logger
from app.config import settings

import os
import sys
import traceback
import pandas as pd
import mlflow

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

logger = get_logger("evaluation")


# =========================
# LOAD DATA
# =========================
def load_data():
    try:
        base_path = os.path.join(settings.BASE_DIR, "data", "feature_engineered")

        X_test = pd.read_csv(os.path.join(base_path, "test_features.csv"))
        y_test = pd.read_csv(os.path.join(base_path, "test_labels.csv")).values.ravel()

        logger.info(f"Loaded test data: X={X_test.shape}, y={y_test.shape}")

        return X_test, y_test

    except Exception as e:
        logger.error(f"Error loading test data: {e}")
        raise


# =========================
# LOAD MODEL
# =========================
def load_model():
    try:
        import cloudpickle

        model_name = "mlops_model"
        model_alias = "staging"
        logger.info(f"Loading model: {model_name}@{model_alias}")

        # Download model artifacts via the model registry URI
        local_path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{model_name}@{model_alias}",
        )
        logger.info(f"Model artifacts downloaded to: {local_path}")

        # Find model.pkl in the downloaded artifacts (mlflow may nest
        # files in subdirectories depending on the artifact store layout)
        model_pkl_path = None
        for root, _, files in os.walk(local_path):
            logger.info(f"  Files in {root}: {files}")
            if "model.pkl" in files:
                model_pkl_path = os.path.join(root, "model.pkl")

        if model_pkl_path is None:
            raise FileNotFoundError(
                f"model.pkl not found in downloaded artifacts at {local_path}"
            )

        logger.info(f"Loading pickle from: {model_pkl_path}")
        with open(model_pkl_path, "rb") as f:
            model = cloudpickle.load(f)

        logger.info("Model loaded successfully")
        return model

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


# =========================
# EVALUATE
# =========================
def evaluate():
    logger.info("========== EVALUATION STARTED ==========")

    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("mlops_experiment")

        X_test, y_test = load_data()
        model = load_model()

        preds = model.predict(X_test)

        # =========================
        # METRICS
        # =========================
        acc = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        try:
            roc_auc = roc_auc_score(y_test, preds)
        except:
            roc_auc = 0.0

        logger.info(f"Accuracy: {acc}")
        logger.info(f"Precision: {precision}")
        logger.info(f"Recall: {recall}")
        logger.info(f"F1 Score: {f1}")

        # =========================
        # ARTIFACTS
        # =========================
        cm = confusion_matrix(y_test, preds)
        report = classification_report(y_test, preds)

        # Save confusion matrix plot
        artifact_dir = os.path.join(settings.BASE_DIR, "artifacts")
        os.makedirs(artifact_dir, exist_ok=True)

        cm_path = os.path.join(artifact_dir, "confusion_matrix.png")

        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.savefig(cm_path)
        plt.close()

        report_path = os.path.join(artifact_dir, "classification_report.txt")
        with open(report_path, "w") as f:
            f.write(report)

        # =========================
        # LOG TO MLFLOW
        # =========================
        with mlflow.start_run(run_name="evaluation"):

            mlflow.set_tags({
                "stage": "evaluation",
                "model_alias": "champion"
            })

            mlflow.log_metrics({
                "accuracy": acc,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "roc_auc": roc_auc
            })

            mlflow.log_artifact(cm_path)
            mlflow.log_artifact(report_path)

        logger.info("========== EVALUATION COMPLETED ==========")

    except Exception as e:
        logger.error("EVALUATION FAILED")
        logger.error(traceback.format_exc())
        sys.exit(1)


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    evaluate()