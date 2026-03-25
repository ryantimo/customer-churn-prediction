"""
ab_test.py
Deterministic A/B test assignment and outcome analysis for retention interventions.

Design:
  - Control:   no intervention
  - Treatment: retention offer (email/discount) for customers with churn_prob >= threshold
  - Assignment is deterministic: hash(customerID) % 2 determines group,
    ensuring the same customer always lands in the same group.
"""

import hashlib
import pandas as pd
import numpy as np
from scipy import stats


# ── Assignment ────────────────────────────────────────────────────────────────

def assign_group(customer_id: str) -> str:
    """Deterministically assign a customer to 'treatment' or 'control'."""
    digest = int(hashlib.md5(customer_id.encode()).hexdigest(), 16)
    return "treatment" if digest % 2 == 0 else "control"


def assign_groups(df: pd.DataFrame, id_col: str = "customerID") -> pd.DataFrame:
    """Add 'ab_group' column to a DataFrame of customers."""
    df = df.copy()
    df["ab_group"] = df[id_col].apply(assign_group)
    return df


# ── Intervention flag ─────────────────────────────────────────────────────────

def flag_for_intervention(
    df: pd.DataFrame,
    churn_prob_col: str = "churn_probability",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Mark which customers should receive the retention offer.
    Only treatment-group customers above the probability threshold are actioned.
    """
    df = df.copy()
    df["should_intervene"] = (
        (df["ab_group"] == "treatment") & (df[churn_prob_col] >= threshold)
    )
    return df


# ── Outcome logging ───────────────────────────────────────────────────────────

def log_outcomes(df: pd.DataFrame, outcome_col: str = "churned_30d") -> pd.DataFrame:
    """
    Summarise observed outcomes per A/B group.
    Expects df to have columns: ab_group, should_intervene, <outcome_col>.
    """
    summary = (
        df.groupby("ab_group")
        .agg(
            customers=(outcome_col, "count"),
            churned=(outcome_col, "sum"),
            churn_rate=(outcome_col, "mean"),
        )
        .round(4)
    )
    return summary


# ── Statistical analysis ──────────────────────────────────────────────────────

def run_significance_test(
    df: pd.DataFrame,
    outcome_col: str = "churned_30d",
    alpha: float = 0.05,
) -> dict:
    """
    Two-proportion z-test comparing churn rates between control and treatment.
    Returns p-value, lift, and whether the result is statistically significant.
    """
    control = df[df["ab_group"] == "control"][outcome_col]
    treatment = df[df["ab_group"] == "treatment"][outcome_col]

    n_ctrl, n_trt = len(control), len(treatment)
    p_ctrl = control.mean()
    p_trt = treatment.mean()

    # Pooled proportion
    p_pool = (control.sum() + treatment.sum()) / (n_ctrl + n_trt)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_ctrl + 1 / n_trt))
    z = (p_trt - p_ctrl) / se if se > 0 else 0.0
    p_value = 2 * stats.norm.sf(abs(z))  # two-tailed

    lift = (p_ctrl - p_trt) / p_ctrl if p_ctrl > 0 else 0.0

    return {
        "control_churn_rate": round(p_ctrl, 4),
        "treatment_churn_rate": round(p_trt, 4),
        "lift": round(lift, 4),
        "z_statistic": round(z, 4),
        "p_value": round(p_value, 4),
        "significant": p_value < alpha,
        "n_control": n_ctrl,
        "n_treatment": n_trt,
    }


def sample_size_required(
    baseline_rate: float = 0.26,
    min_detectable_lift: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """
    Estimate required sample size per group for a two-proportion test.
    Uses normal approximation (Cohen's h effect size).
    """
    treatment_rate = baseline_rate * (1 - min_detectable_lift)
    effect_size = 2 * np.arcsin(np.sqrt(baseline_rate)) - 2 * np.arcsin(np.sqrt(treatment_rate))

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n = ((z_alpha + z_beta) / effect_size) ** 2

    return int(np.ceil(n))
