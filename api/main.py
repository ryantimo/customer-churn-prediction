"""
main.py
FastAPI app for customer churn prediction.

Run locally:
    uvicorn api.main:app --reload --port 8000

Or via Docker:
    docker-compose up
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.model import load_model
from src.features import encode_categoricals, engineer_features, get_feature_columns
from api.schemas import CustomerFeatures, ChurnPrediction

MODEL_PATH = os.getenv("MODEL_PATH", "models/xgb_churn.joblib")
FEATURE_COLS_PATH = os.getenv("FEATURE_COLS_PATH", "models/feature_cols.joblib")

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["model"] = load_model(MODEL_PATH)
    if os.path.exists(FEATURE_COLS_PATH):
        _state["feature_cols"] = joblib.load(FEATURE_COLS_PATH)
    else:
        _state["feature_cols"] = None
    yield
    _state.clear()


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts telecom customer churn probability using XGBoost.",
    version="1.0.0",
    lifespan=lifespan,
)


def _preprocess(customer: CustomerFeatures) -> pd.DataFrame:
    df = pd.DataFrame([customer.model_dump()])
    df = encode_categoricals(df)
    df = engineer_features(df)
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]

    # Align to training columns if available
    if _state.get("feature_cols") is not None:
        X = X.reindex(columns=_state["feature_cols"], fill_value=0)

    return X


def _risk_tier(prob: float) -> str:
    if prob >= 0.6:
        return "High Risk"
    if prob >= 0.3:
        return "Medium Risk"
    return "Low Risk"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in _state}


@app.post("/predict", response_model=ChurnPrediction)
def predict(customer: CustomerFeatures):
    try:
        X = _preprocess(customer)
        prob = float(_state["model"].predict_proba(X)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    return ChurnPrediction(
        customer_id=customer.customerID,
        churn_probability=round(prob, 4),
        risk_tier=_risk_tier(prob),
        will_churn=prob >= 0.5,
    )


@app.post("/predict/batch", response_model=list[ChurnPrediction])
def predict_batch(customers: list[CustomerFeatures]):
    if len(customers) > 1000:
        raise HTTPException(status_code=400, detail="Batch size limited to 1000.")
    return [predict(c) for c in customers]
