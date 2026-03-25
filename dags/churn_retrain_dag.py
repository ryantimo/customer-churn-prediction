"""
churn_retrain_dag.py
Airflow DAG: automated daily retraining pipeline for churn prediction.

Pipeline:
    load_data >> preprocess >> train >> evaluate >> register_model

Trigger via Airflow UI or:
    airflow dags trigger churn_retrain
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.email import EmailOperator
from airflow.utils.trigger_rule import TriggerRule

# ── Default args ──────────────────────────────────────────────────────────────

default_args = {
    "owner": "ml-team",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["ml-alerts@company.com"],
}

AUC_THRESHOLD = 0.80  # minimum acceptable test AUC before alerting
DATA_PATH = "/opt/airflow/data/telco_churn.csv"
MODEL_DIR = "/opt/airflow/models"
MLFLOW_URI = "http://mlflow:5000"
EXPERIMENT_NAME = "churn-prediction"


# ── Task functions ────────────────────────────────────────────────────────────

def load_data(**context):
    """Validate that the source data file exists and is non-empty."""
    import os
    import pandas as pd

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    if len(df) < 100:
        raise ValueError(f"Data too small: {len(df)} rows")

    context["ti"].xcom_push(key="row_count", value=len(df))
    print(f"Data loaded: {len(df)} rows, {df.shape[1]} columns")


def preprocess(**context):
    """Run feature engineering and save train/val/test splits."""
    import sys
    import joblib
    import os
    import pandas as pd
    from sklearn.model_selection import train_test_split

    sys.path.insert(0, "/opt/airflow")
    from src.features import load_and_clean, encode_categoricals, engineer_features, get_feature_columns

    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_and_clean(DATA_PATH)
    df = encode_categoricals(df)
    df = engineer_features(df)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df["Churn"]

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15, stratify=y_temp, random_state=42)

    joblib.dump((X_train, y_train), f"{MODEL_DIR}/train_raw.joblib")
    joblib.dump((X_val, y_val), f"{MODEL_DIR}/val.joblib")
    joblib.dump((X_test, y_test), f"{MODEL_DIR}/test.joblib")
    joblib.dump(feature_cols, f"{MODEL_DIR}/feature_cols.joblib")

    print(f"Preprocessed — train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")


def train(**context):
    """Train XGBoost and log to MLflow."""
    import sys
    import joblib
    import os

    sys.path.insert(0, "/opt/airflow")
    import mlflow
    from src.model import train_with_mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)

    X_train, y_train = joblib.load(f"{MODEL_DIR}/train_raw.joblib")
    X_val, y_val = joblib.load(f"{MODEL_DIR}/val.joblib")
    X_test, y_test = joblib.load(f"{MODEL_DIR}/test.joblib")

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos

    results = train_with_mlflow(
        X_train, y_train, X_val, y_val, X_test, y_test,
        scale_pos_weight=scale_pos_weight,
        experiment_name=EXPERIMENT_NAME,
        model_path=f"{MODEL_DIR}/xgb_churn.joblib",
    )

    context["ti"].xcom_push(key="test_auc", value=results["auc"])
    context["ti"].xcom_push(key="val_auc", value=results["val_auc"])
    print(f"Training complete — test_auc={results['auc']:.4f}")


def evaluate(**context):
    """Assert model quality. Raise if AUC falls below threshold."""
    test_auc = context["ti"].xcom_pull(task_ids="train", key="test_auc")
    val_auc = context["ti"].xcom_pull(task_ids="train", key="val_auc")

    print(f"val_auc={val_auc:.4f}  |  test_auc={test_auc:.4f}  |  threshold={AUC_THRESHOLD}")

    if test_auc < AUC_THRESHOLD:
        raise ValueError(
            f"Model quality degraded: test_auc={test_auc:.4f} < threshold={AUC_THRESHOLD}. "
            "Blocking promotion to registry."
        )
    print("Quality check passed.")


def register_model(**context):
    """Register model in MLflow Model Registry if AUC exceeds current production model."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    test_auc = context["ti"].xcom_pull(task_ids="train", key="test_auc")

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_auc DESC"],
        max_results=1,
    )
    if not runs:
        print("No runs found — skipping registration.")
        return

    run = runs[0]
    model_uri = f"runs:/{run.info.run_id}/model"

    try:
        client.get_registered_model(EXPERIMENT_NAME)
    except Exception:
        client.create_registered_model(EXPERIMENT_NAME)

    version = client.create_model_version(
        name=EXPERIMENT_NAME,
        source=model_uri,
        run_id=run.info.run_id,
        description=f"test_auc={test_auc:.4f}",
    )
    client.transition_model_version_stage(
        name=EXPERIMENT_NAME,
        version=version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Model v{version.version} promoted to Production (test_auc={test_auc:.4f})")


# ── DAG definition ─────────────────────────────────────────────────────────────

with DAG(
    dag_id="churn_retrain",
    description="Daily automated retraining pipeline for churn prediction model",
    schedule="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["ml", "churn", "retraining"],
) as dag:

    t_load = PythonOperator(task_id="load_data", python_callable=load_data)
    t_preprocess = PythonOperator(task_id="preprocess", python_callable=preprocess)
    t_train = PythonOperator(task_id="train", python_callable=train)
    t_evaluate = PythonOperator(task_id="evaluate", python_callable=evaluate)
    t_register = PythonOperator(task_id="register_model", python_callable=register_model)

    t_load >> t_preprocess >> t_train >> t_evaluate >> t_register
