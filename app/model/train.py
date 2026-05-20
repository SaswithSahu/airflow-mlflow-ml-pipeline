from app.core.logger import get_logger
from app.config import settings

import os
import sys
import traceback
import pandas as pd
import optuna
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.models.signature import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

logger = get_logger("train")


# =========================
# DATA LOADING
# =========================
def load_data():
    try:
        base_path = os.path.join(settings.BASE_DIR, "data", "feature_engineered")

        X_path = os.path.join(base_path, "train_features.csv")
        y_path = os.path.join(base_path, "train_labels.csv")

        if not os.path.exists(X_path) or not os.path.exists(y_path):
            raise FileNotFoundError("Training data files not found")

        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).values.ravel()

        logger.info(f"Loaded data: X={X.shape}, y={y.shape}")

        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    except Exception as e:
        logger.error(f"Data loading failed: {e}")
        raise


# =========================
# MODEL SEARCH SPACE
# =========================
def get_model_and_params(trial):
    model_name = trial.suggest_categorical("model", [
        "decision_tree",
        "random_forest",
        "logistic_regression",
        "svm"
    ])

    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=trial.suggest_int("max_depth", 2, 20),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
            class_weight="balanced"
        )

    elif model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 200),
            max_depth=trial.suggest_int("max_depth", 2, 20),
            class_weight="balanced"
        )

    elif model_name == "logistic_regression":
        return LogisticRegression(
            C=trial.suggest_float("C", 0.01, 10),
            max_iter=200,
            class_weight="balanced"
        )

    elif model_name == "svm":
        return SVC(
            C=trial.suggest_float("C", 0.1, 10),
            kernel=trial.suggest_categorical("kernel", ["linear", "rbf"]),
            class_weight="balanced"
        )


# =========================
# MLFLOW SAFE SETUP
# =========================
def setup_mlflow():
    try:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("mlops_experiment")

        logger.info(f"MLflow tracking URI: {settings.MLFLOW_TRACKING_URI}")

    except Exception as e:
        logger.warning(f"MLflow server not reachable, falling back to local: {e}")
        mlflow.set_tracking_uri("file:./mlruns")


# =========================
# TRAINING FUNCTION
# =========================
def train_model():
    logger.info("========== TRAINING STARTED ==========")

    try:
        # Setup MLflow
        setup_mlflow()

        # Load data
        X_train, X_val, y_train, y_val = load_data()

        best_model = None
        best_score = 0
        best_run_id = None

        # =========================
        # OPTUNA OBJECTIVE
        # =========================
        def objective(trial):
            nonlocal best_model, best_score, best_run_id

            try:
                model = get_model_and_params(trial)

                with mlflow.start_run(nested=True):
                    model.fit(X_train, y_train)

                    preds = model.predict(X_val)
                    score = f1_score(y_val, preds, average="macro", zero_division=0)

                    mlflow.log_params(trial.params)
                    mlflow.log_metric("f1_macro", score)

                    logger.info(f"Trial {trial.number} → F1-macro: {score:.4f}")

                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_run_id = mlflow.active_run().info.run_id

                return score

            except Exception as e:
                logger.error(f"Trial failed: {e}")
                return 0.0

        # =========================
        # RUN OPTUNA
        # =========================
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=20)

        if best_model is None:
            raise RuntimeError("No valid model trained")

        logger.info(f"Best F1-macro: {best_score:.4f}")

        # =========================
        # MODEL LOGGING + REGISTRY
        # =========================
        with mlflow.start_run(run_name="best_model"):

            input_example = X_val.iloc[:5]
            signature = infer_signature(X_val, best_model.predict(X_val))

            mlflow.set_tags({
                "project": "mlops-pipeline",
                "stage": "training",
                "model_type": type(best_model).__name__
            })

            mlflow.sklearn.log_model(
                sk_model=best_model,
                artifact_path="model",
                input_example=input_example,
                signature=signature
            )

            run_id = mlflow.active_run().info.run_id
            model_uri = f"runs:/{run_id}/model"

            client = MlflowClient()
            model_name = "mlops_model"

            try:
                client.create_registered_model(model_name)
            except Exception:
                logger.info("Model already exists")

            model_version = client.create_model_version(
                name=model_name,
                source=model_uri,
                run_id=run_id
            )

            # Add descriptions
            client.update_registered_model(
                name=model_name,
                description="MLOps pipeline model for depression prediction"
            )

            client.update_model_version(
                name=model_name,
                version=model_version.version,
                description="Best model selected via Optuna"
            )

            # Add tags
            client.set_model_version_tag(model_name, model_version.version, "f1_macro", str(best_score))
            client.set_model_version_tag(model_name, model_version.version, "model_type", type(best_model).__name__)

            # Alias
            client.set_registered_model_alias(
                name=model_name,
                alias="staging",
                version=model_version.version
            )

        logger.info("========== TRAINING COMPLETED ==========")

    except Exception as e:
        logger.error("TRAINING FAILED")
        logger.error(traceback.format_exc())
        sys.exit(1)


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    train_model()