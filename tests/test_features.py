"""
test_features.py
Unit tests for feature engineering functions.
Run with: pytest tests/
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import engineer_features, encode_categoricals, get_feature_columns


@pytest.fixture
def sample_df():
    """Minimal synthetic dataframe matching Telco schema."""
    return pd.DataFrame({
        "customerID": ["001", "002", "003"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": [1, 24, 60],
        "PhoneService": ["Yes", "Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
        "MonthlyCharges": [29.85, 56.95, 20.25],
        "TotalCharges": [29.85, 1889.5, 1200.0],
        "Churn": [0, 0, 1],
    })


def test_engineer_features_creates_charges_per_tenure(sample_df):
    result = engineer_features(sample_df)
    assert "charges_per_tenure" in result.columns
    assert result["charges_per_tenure"].isnull().sum() == 0


def test_engineer_features_early_tenure_flag(sample_df):
    result = engineer_features(sample_df)
    assert "is_early_tenure" in result.columns
    # tenure=1 should be flagged as early
    assert result.loc[result["tenure"] == 1, "is_early_tenure"].values[0] == 1
    # tenure=60 should not be flagged
    assert result.loc[result["tenure"] == 60, "is_early_tenure"].values[0] == 0


def test_engineer_features_no_mutation(sample_df):
    original_cols = list(sample_df.columns)
    _ = engineer_features(sample_df)
    assert list(sample_df.columns) == original_cols  # original df unchanged


def test_get_feature_columns_excludes_target_and_id(sample_df):
    df_engineered = engineer_features(sample_df)
    features = get_feature_columns(df_engineered)
    assert "Churn" not in features
    assert "customerID" not in features
    assert len(features) > 0
