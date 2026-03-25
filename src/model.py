"""
model.py
Training, evaluation, and persistence utilities for churn prediction.
"""

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, RocCurveDisplay
)
from xgboost import XGBClassifier


def get_xgb_model(scale_pos_weight: float = 1.0) -> XGBClassifier:
    """Return configured XGBoost classifier."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,  # handles class imbalance
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )


def cross_validate(model, X, y, cv: int = 5) -> dict:
    """Run stratified k-fold CV and return mean/std AUC."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    return {
        "mean_auc": scores.mean(),
        "std_auc": scores.std(),
        "scores": scores,
    }


def evaluate(model, X_test, y_test) -> dict:
    """Return full evaluation metrics on held-out test set."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "auc": roc_auc_score(y_test, y_proba),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_proba": y_proba,
    }


def save_model(model, path: str = "models/xgb_churn.joblib"):
    """Persist trained model to disk."""
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path: str = "models/xgb_churn.joblib"):
    """Load persisted model."""
    return joblib.load(path)


def train_with_mlflow(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    scale_pos_weight: float = 1.0,
    experiment_name: str = "churn-prediction",
    model_path: str = "models/xgb_churn.joblib",
) -> dict:
    """Train XGBoost and log params, metrics, and model artifact to MLflow."""
    import mlflow
    import mlflow.xgboost

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run():
        model = get_xgb_model(scale_pos_weight=scale_pos_weight)
        params = model.get_params()

        mlflow.log_params({
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
            "learning_rate": params["learning_rate"],
            "subsample": params["subsample"],
            "colsample_bytree": params["colsample_bytree"],
            "scale_pos_weight": scale_pos_weight,
        })

        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        results = evaluate(model, X_test, y_test)
        report = results["report"]

        mlflow.log_metrics({
            "val_auc": val_auc,
            "test_auc": results["auc"],
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1": report["1"]["f1-score"],
        })

        mlflow.xgboost.log_model(model, artifact_path="model")
        save_model(model, model_path)

        run_id = mlflow.active_run().info.run_id
        print(f"MLflow run_id: {run_id}  |  val_auc={val_auc:.4f}  |  test_auc={results['auc']:.4f}")

    return {"model": model, "val_auc": val_auc, **results}
