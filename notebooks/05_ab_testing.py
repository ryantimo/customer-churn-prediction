# %% [markdown]
# # 05 — A/B Test: Retention Intervention Analysis
#
# **Goal:** Simulate and analyse a retention A/B test where the churn model
# scores customers and the treatment group receives a targeted retention offer.
#
# **Design:**
# - Control: no action
# - Treatment: customers with churn_prob >= 0.5 receive a retention offer
# - Assignment: deterministic via hash(customerID) — same customer always in same group

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from src.ab_test import (
    assign_groups,
    flag_for_intervention,
    log_outcomes,
    run_significance_test,
    sample_size_required,
)
from src.model import load_model

np.random.seed(42)

# %%
# --- Required sample size before running the experiment ---
n_per_group = sample_size_required(
    baseline_rate=0.26,        # historical churn rate
    min_detectable_lift=0.10,  # we want to detect >= 10% relative reduction
    alpha=0.05,
    power=0.80,
)
print(f"Required sample size per group: {n_per_group:,}")
print(f"Total customers needed: {n_per_group * 2:,}")

# %%
# --- Load test data and model scores ---
X_test, y_test = joblib.load("../models/test.joblib")
model = load_model("../models/xgb_churn.joblib")
feature_cols = joblib.load("../models/feature_cols.joblib")

# Reload customer IDs (stored during preprocessing in a real pipeline)
# Here we reconstruct synthetic IDs for demonstration
customer_ids = [f"CUST_{i:04d}" for i in range(len(X_test))]

df = pd.DataFrame({"customerID": customer_ids, "actual_churn": y_test.values})
df["churn_probability"] = model.predict_proba(X_test)[:, 1]

# %%
# --- Assign A/B groups ---
df = assign_groups(df, id_col="customerID")
df = flag_for_intervention(df, churn_prob_col="churn_probability", threshold=0.5)

print(f"\nGroup sizes:")
print(df["ab_group"].value_counts().to_string())
print(f"\nIntervention reach: {df['should_intervene'].sum():,} customers")

# %%
# --- Simulate 30-day outcomes ---
# Treatment customers who received an offer have a 15% relative reduction in churn
# This simulates a realistic retention campaign effect.
INTERVENTION_LIFT = 0.15

df["churned_30d"] = df["actual_churn"].copy()
intervened = df["should_intervene"]
df.loc[intervened, "churned_30d"] = np.random.binomial(
    1,
    df.loc[intervened, "churn_probability"] * (1 - INTERVENTION_LIFT),
)

# %%
# --- Outcome summary ---
summary = log_outcomes(df, outcome_col="churned_30d")
print("\nOutcome Summary:")
print(summary.to_string())

# %%
# --- Statistical significance test ---
results = run_significance_test(df, outcome_col="churned_30d")

print("\n--- A/B Test Results ---")
for k, v in results.items():
    print(f"  {k}: {v}")

# %%
# --- Visualisation: Churn rate by group ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Bar chart: churn rates
groups = ["control", "treatment"]
rates = [results["control_churn_rate"], results["treatment_churn_rate"]]
colors = ["#B0C4DE", "#E8624C"]
axes[0].bar(groups, rates, color=colors, width=0.4)
axes[0].set_ylim(0, 0.4)
axes[0].set_ylabel("30-day Churn Rate")
axes[0].set_title(
    f"Churn Rate by Group\n"
    f"Lift = {results['lift']:.1%}  |  p = {results['p_value']:.3f}"
    f"  {'✓ Significant' if results['significant'] else '✗ Not significant'}"
)
for i, (g, r) in enumerate(zip(groups, rates)):
    axes[0].text(i, r + 0.005, f"{r:.1%}", ha="center", fontsize=12, fontweight="bold")

# Distribution: churn probability by group
for group, color in zip(["control", "treatment"], colors):
    subset = df[df["ab_group"] == group]["churn_probability"]
    subset.plot.kde(ax=axes[1], label=group, color=color)
axes[1].axvline(0.5, color="gray", linestyle="--", lw=1.5, label="intervention threshold")
axes[1].set_title("Churn Probability Distribution by Group")
axes[1].set_xlabel("Predicted Churn Probability")
axes[1].legend()

plt.tight_layout()
plt.savefig("../reports/05_ab_test_results.png", dpi=150)
plt.show()

# %%
# --- Business impact ---
avg_clv = 500  # $500 average customer lifetime value
churns_prevented = int(
    results["n_treatment"] * (results["control_churn_rate"] - results["treatment_churn_rate"])
)
revenue_retained = churns_prevented * avg_clv

print(f"\n--- Business Impact ---")
print(f"  Churns prevented:  {churns_prevented:,}")
print(f"  Revenue retained:  ${revenue_retained:,.0f}  (@ ${avg_clv} CLV per customer)")
