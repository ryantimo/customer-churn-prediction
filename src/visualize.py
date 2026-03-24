"""
visualize.py
Reusable plotting functions for EDA and model evaluation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import shap


PALETTE = {"No": "#4C9BE8", "Yes": "#E8624C"}


def plot_churn_distribution(df, target_col="Churn", ax=None):
    """Bar chart of churn class distribution."""
    ax = ax or plt.gca()
    counts = df[target_col].value_counts()
    ax.bar(counts.index, counts.values, color=[PALETTE.get(k, "#888") for k in counts.index])
    ax.set_title("Churn Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, f"{v:,}\n({v/len(df)*100:.1f}%)", ha="center", fontsize=10)
    return ax


def plot_numeric_distributions(df, numeric_cols, hue="Churn"):
    """KDE plots for numeric features split by churn."""
    n = len(numeric_cols)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    for ax, col in zip(axes, numeric_cols):
        for label, group in df.groupby(hue):
            group[col].plot.kde(ax=ax, label=label, color=PALETTE.get(str(label), "#888"))
        ax.set_title(col)
        ax.legend()
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm, ax=None):
    """Annotated heatmap of confusion matrix."""
    ax = ax or plt.gca()
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax
    )
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title("Confusion Matrix")
    return ax


def plot_shap_summary(model, X_test, max_display=15):
    """SHAP summary bar + beeswarm plots."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, max_display=max_display, show=False)
    plt.tight_layout()
    return shap_values


def plot_roc_curve(fpr, tpr, auc_score, ax=None):
    """Clean ROC curve with AUC annotation."""
    ax = ax or plt.gca()
    ax.plot(fpr, tpr, color="#4C9BE8", lw=2, label=f"XGBoost (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    return ax
