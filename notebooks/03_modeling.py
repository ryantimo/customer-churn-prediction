# %% [markdown]
# # 03 — Modeling
# **Goal:** Train and compare three models. Select best performer for explainability.
#
# Models: Logistic Regression (baseline) → Random Forest → XGBoost (tuned)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold
import sys
sys.path.insert(0, "..")
from src.model import get_xgb_model, cross_validate, evaluate, save_model

# %%
# Load preprocessed data
X_train_raw, y_train = joblib.load("../models/train_raw.joblib")
X_train_scaled, _ = joblib.load("../models/train_scaled.joblib")
X_val, y_val = joblib.load("../models/val.joblib")
X_val_scaled, _ = joblib.load("../models/val_scaled.joblib")
X_test, y_test = joblib.load("../models/test.joblib")

print(f"Train: {X_train_raw.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

# %%
# --- Model 1: Logistic Regression (baseline) ---
lr = LogisticRegression(max_iter=500, C=0.1, random_state=42)
lr.fit(X_train_scaled, y_train)

lr_val_auc = roc_auc_score(y_val, lr.predict_proba(X_val_scaled)[:, 1])
print(f"Logistic Regression — Val AUC: {lr_val_auc:.4f}")

# %%
# --- Model 2: Random Forest ---
rf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5,
                             random_state=42, n_jobs=-1)
rf.fit(X_train_raw, y_train)

rf_val_auc = roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1])
print(f"Random Forest — Val AUC: {rf_val_auc:.4f}")

# %%
# --- Model 3: XGBoost ---
xgb = get_xgb_model()
xgb.fit(
    X_train_raw, y_train,
    eval_set=[(X_val, y_val)],
    verbose=50
)

xgb_val_auc = roc_auc_score(y_val, xgb.predict_proba(X_val)[:, 1])
print(f"\nXGBoost — Val AUC: {xgb_val_auc:.4f}")

# %%
# --- Model Comparison Chart ---
models = {
    "Logistic Regression": lr_val_auc,
    "Random Forest": rf_val_auc,
    "XGBoost": xgb_val_auc,
}

fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#B0C4DE", "#7BA7D4", "#E8624C"]
bars = ax.barh(list(models.keys()), list(models.values()), color=colors, height=0.5)
ax.set_xlim(0.7, 0.9)
ax.axvline(0.76, color="#999", linestyle="--", lw=1.5, label="LR baseline")
ax.set_xlabel("Validation AUC-ROC")
ax.set_title("Model Comparison — Validation AUC", fontsize=13)
for bar, v in zip(bars, models.values()):
    ax.text(v + 0.002, bar.get_y() + bar.get_height()/2, f"{v:.4f}",
            va="center", fontsize=11)
plt.tight_layout()
plt.savefig("../reports/03_model_comparison.png", dpi=150)
plt.show()

# %%
# --- ROC Curve Comparison ---
fig, ax = plt.subplots(figsize=(7, 6))

for name, model, X in [
    ("Logistic Regression", lr, X_val_scaled),
    ("Random Forest", rf, X_val),
    ("XGBoost", xgb, X_val),
]:
    RocCurveDisplay.from_estimator(model, X, y_val, ax=ax, name=name)

ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title("ROC Curves — Validation Set", fontsize=13)
plt.tight_layout()
plt.savefig("../reports/03_roc_curves.png", dpi=150)
plt.show()

# %%
# --- Final evaluation on held-out TEST set ---
print("=" * 50)
print("FINAL TEST SET EVALUATION — XGBoost")
print("=" * 50)
results = evaluate(xgb, X_test, y_test)
print(f"Test AUC:  {results['auc']:.4f}")
print(f"\nClassification Report:\n")
report_df = pd.DataFrame(results["report"]).transpose()
print(report_df.round(3))

# %%
# Save winning model
save_model(xgb, "../models/xgb_churn.joblib")
print("\nModel saved. Proceed to 04_evaluation.ipynb for SHAP analysis.")
