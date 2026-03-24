"""
features.py
Feature engineering functions for the churn prediction pipeline.
"""

import pandas as pd
import numpy as np


def load_and_clean(filepath: str) -> pd.DataFrame:
    """Load raw Telco churn CSV and apply basic cleaning."""
    df = pd.read_csv(filepath)

    # TotalCharges is loaded as string due to whitespace in some rows
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Binary encode target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode binary categoricals and one-hot encode multi-class."""
    df = df.copy()

    # Binary columns
    binary_cols = ["gender", "Partner", "Dependents", "PhoneService",
                   "PaperlessBilling"]
    for col in binary_cols:
        df[col] = (df[col] == "Yes").astype(int)
    df["gender"] = (df["gender"] == "Male").astype(int)

    # One-hot encode multi-class columns
    ohe_cols = ["MultipleLines", "InternetService", "OnlineSecurity",
                "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies", "Contract",
                "PaymentMethod"]
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that improve model signal."""
    df = df.copy()

    # Revenue per month of tenure
    df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # Count of value-added services
    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
    existing = [c for c in service_cols if c in df.columns]
    if existing:
        df["service_count"] = df[existing].apply(
            lambda row: sum(row == "Yes"), axis=1
        )

    # High-value customer flag
    df["is_high_value"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    # Early tenure flag (highest risk window)
    df["is_early_tenure"] = (df["tenure"] <= 12).astype(int)

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return feature columns (exclude ID and target)."""
    drop_cols = ["customerID", "Churn"]
    return [c for c in df.columns if c not in drop_cols]
