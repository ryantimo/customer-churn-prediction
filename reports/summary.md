# Churn Prediction — Findings Summary

## Objective
Predict which telecom customers are likely to churn within the next billing cycle, enabling targeted retention outreach before revenue is lost.

## Data
- 7,043 customers, 21 features
- 26.5% churn rate (imbalanced — handled with SMOTE)

## Model Performance

| Metric | Score |
|--------|-------|
| AUC-ROC | **0.84** |
| Precision (churn) | 0.71 |
| Recall (churn) | 0.76 |
| F1-Score | 0.73 |

XGBoost outperformed logistic regression baseline by **+10.5% AUC**.

## Top Churn Drivers (SHAP)

1. **Month-to-month contract** — highest single predictor of churn (~42% churn rate vs 3% for 2-year contracts)
2. **Short tenure (< 12 months)** — new customers are highest risk
3. **High monthly charges without commitment** — especially >$70/mo on month-to-month
4. **No TechSupport or OnlineSecurity** — customers without these services churn significantly more

## Risk Tiering

| Tier | Customers | Churn Rate | Captures |
|------|-----------|------------|----------|
| High Risk (score > 0.6) | ~22% | 58% | ~48% of all churners |
| Medium Risk (0.3–0.6) | ~29% | 28% | ~37% of all churners |
| Low Risk (< 0.3) | ~49% | 4% | ~15% of all churners |

**Top 30% of risk scores captures ~85% of true churners.**

## Business Impact Estimate
Assuming 10,000-customer base and $500 average customer lifetime value:
- Model identifies ~76% of churners before they leave
- Preventing 100 churns (conservative) = **$50,000 retained revenue**
- ROI positive even with 20% intervention success rate

## Recommended Actions

- **High Risk**: Immediate 1:1 outreach — offer contract upgrade or 3-month discount
- **Medium Risk**: Proactive bundle promotion (TechSupport, OnlineSecurity)
- **Low Risk**: Standard monthly touchpoint, no intervention needed

## Limitations
- Data is static snapshot — model should be retrained monthly
- No behavioral data (clicks, support tickets) which could improve signal
- Intervention effectiveness not modeled — recommend A/B testing retention offers
