# %% [markdown]
# # 02 — Preprocessing & Feature Engineering
# **Goal:** Build a clean, model-ready feature matrix.
# Steps: encode categoricals → engineer features → handle class imbalance (SMOTE) → split.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import sys
sys.path.insert(0, "..")
from src.features import load_and_clean, encode_categoricals, engineer_features, get_feature_columns

# %%
DATA_PATH = "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = load_and_clean(DATA_PATH)
print(f"Raw shape: {df.shape}")
print(f"Churn rate: {df['Churn'].mean():.1%}")

# %%
# --- Step 1: Engineer features BEFORE encoding ---
# (so we can use original string values in feature logic)
df = engineer_features(df)
print("New engineered features:", ["charges_per_tenure", "service_count",
                                    "is_high_value", "is_early_tenure"])

# %%
# --- Step 2: Encode categoricals ---
df_encoded = encode_categoricals(df)
print(f"Shape after encoding: {df_encoded.shape}")
df_encoded.head(2)

# %%
# --- Step 3: Train / val / test split (70 / 15 / 15) ---
FEATURE_COLS = get_feature_columns(df_encoded)
X = df_encoded[FEATURE_COLS]
y = df_encoded["Churn"]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15,
                                                    stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176,
                                                   stratify=y_temp, random_state=42)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Churn rate — Train: {y_train.mean():.1%}, Val: {y_val.mean():.1%}, Test: {y_test.mean():.1%}")

# %%
# --- Step 4: Handle class imbalance with SMOTE ---
# Apply ONLY to training set (never val or test)
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"\nBefore SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE:  {pd.Series(y_train_resampled).value_counts().to_dict()}")

# %%
# --- Step 5: Scale numeric features ---
# Note: XGBoost doesn't require scaling, but it helps logistic regression baseline
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges",
                "charges_per_tenure", "service_count"]

scaler = StandardScaler()
X_train_scaled = X_train_resampled.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

X_train_scaled[NUMERIC_COLS] = scaler.fit_transform(X_train_resampled[NUMERIC_COLS])
X_val_scaled[NUMERIC_COLS] = scaler.transform(X_val[NUMERIC_COLS])
X_test_scaled[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

# %%
# --- Save processed splits ---
joblib.dump((X_train_resampled, y_train_resampled), "../models/train_raw.joblib")
joblib.dump((X_train_scaled, y_train_resampled), "../models/train_scaled.joblib")
joblib.dump((X_val, y_val), "../models/val.joblib")
joblib.dump((X_val_scaled, y_val), "../models/val_scaled.joblib")
joblib.dump((X_test, y_test), "../models/test.joblib")
joblib.dump((X_test_scaled, y_test), "../models/test_scaled.joblib")
joblib.dump(scaler, "../models/scaler.joblib")
joblib.dump(FEATURE_COLS, "../models/feature_cols.joblib")

print("All splits saved to /models/")

# %%
# Quick sanity check — feature list
print(f"\nTotal features: {len(FEATURE_COLS)}")
print("Sample:", FEATURE_COLS[:10])
