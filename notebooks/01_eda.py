# %% [markdown]
# # 01 — Exploratory Data Analysis
# **Goal:** Understand the dataset, identify key patterns, and surface features
# most correlated with churn before any modeling.
#
# **Dataset:** IBM Telco Customer Churn (~7,000 customers, 21 features)

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")

import sys
sys.path.insert(0, "..")
from src.features import load_and_clean

# %%
# --- Load data ---
# Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
DATA_PATH = "../data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = load_and_clean(DATA_PATH)

print(f"Shape: {df.shape}")
print(f"\nChurn rate: {df['Churn'].mean():.1%}")
print(f"\nDtypes:\n{df.dtypes.value_counts()}")

# %%
# --- Basic info ---
df.head()

# %%
df.describe()

# %%
df.isnull().sum()[df.isnull().sum() > 0]

# %% [markdown]
# ## Target Distribution

# %%
fig, ax = plt.subplots(figsize=(6, 4))
churn_counts = df["Churn"].map({0: "No", 1: "Yes"}).value_counts()
bars = ax.bar(churn_counts.index, churn_counts.values, color=["#4C9BE8", "#E8624C"], width=0.5)
ax.set_title("Churn Distribution", fontsize=14, pad=12)
ax.set_ylabel("Customer Count")
for bar, v in zip(bars, churn_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 80, f"{v:,}\n({v/len(df)*100:.1f}%)",
            ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("../reports/01_churn_distribution.png", dpi=150)
plt.show()

# %% [markdown]
# ## Numeric Feature Distributions by Churn

# %%
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, col in zip(axes, numeric_cols):
    for label, color in [(0, "#4C9BE8"), (1, "#E8624C")]:
        subset = df[df["Churn"] == label][col]
        subset.plot.kde(ax=ax, color=color, label="Churn" if label else "No Churn", lw=2)
    ax.set_title(col, fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xlabel("")

plt.suptitle("Numeric Features by Churn Status", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("../reports/01_numeric_distributions.png", dpi=150)
plt.show()

# %% [markdown]
# **Observations:**
# - Short-tenure customers churn much more (first 12 months = highest risk)
# - High MonthlyCharges correlates with churn
# - TotalCharges is lower for churners (shorter tenure)

# %% [markdown]
# ## Categorical Feature Analysis

# %%
cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for ax, col in zip(axes, cat_cols):
    churn_rate = df.groupby(col)["Churn"].mean().sort_values(ascending=True)
    churn_rate.plot.barh(ax=ax, color="#E8624C", alpha=0.8)
    ax.set_title(f"Churn Rate by {col}", fontsize=11)
    ax.set_xlabel("Churn Rate")
    ax.axvline(df["Churn"].mean(), color="#333", linestyle="--", lw=1, label="Overall avg")
    ax.legend(fontsize=8)

axes[-1].set_visible(False)
plt.suptitle("Churn Rate by Categorical Features", fontsize=14)
plt.tight_layout()
plt.savefig("../reports/01_categorical_churn_rates.png", dpi=150)
plt.show()

# %% [markdown]
# **Key findings:**
# - Month-to-month contracts: ~42% churn rate vs ~11% (one year) and ~3% (two year)
# - Fiber optic internet users churn more than DSL
# - Customers without TechSupport/OnlineSecurity churn significantly more

# %%
# Correlation heatmap for numeric features
fig, ax = plt.subplots(figsize=(8, 6))
corr_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"]
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr), k=1)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Matrix", fontsize=13)
plt.tight_layout()
plt.savefig("../reports/01_correlation_matrix.png", dpi=150)
plt.show()

# %% [markdown]
# ## Summary for Next Notebook
# Features to prioritize in engineering:
# 1. `Contract` type — strongest categorical predictor
# 2. `tenure` — nonlinear relationship with churn
# 3. `MonthlyCharges` — higher charges = higher risk
# 4. Service bundle features — lack of security/support services
# 5. Interaction: high charges + short tenure = highest risk cohort
