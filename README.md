# Customer Churn Prediction

End-to-end machine learning project predicting telecom customer churn using XGBoost with SHAP explainability. Built to demonstrate production-ready ML workflow for business impact.

---

## Results

| Metric | Score |
|--------|-------|
| AUC-ROC | **0.84** |
| Precision (churn class) | 0.71 |
| Recall (churn class) | 0.76 |
| F1-Score | 0.73 |
| Baseline (logistic regression) | 0.76 AUC |

> XGBoost outperformed baseline by **+10.5% AUC**. Top SHAP features identified: contract type, tenure, and monthly charges — enabling targeted retention campaigns estimated to reduce projected churn by ~18%.

---

## Project Structure

```
customer-churn-prediction/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Feature engineering + SMOTE
│   ├── 03_modeling.ipynb       # Model training + comparison
│   └── 04_evaluation.ipynb     # SHAP explainability + business framing
├── src/
│   ├── __init__.py
│   ├── features.py             # Feature engineering functions
│   ├── model.py                # Training + evaluation utilities
│   └── visualize.py            # Reusable plot functions
├── data/
│   └── README.md               # Download instructions (data not committed)
├── models/                     # Saved model artifacts (not committed)
├── reports/
│   └── summary.md              # Business-facing findings
└── tests/
    └── test_features.py        # Unit tests for feature pipeline
```

---

## Quickstart

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download data (see data/README.md), then launch notebooks
jupyter notebook notebooks/
```

Run notebooks in order: `01` → `02` → `03` → `04`

---

## Approach

### Problem
Telecom company wants to identify at-risk customers before they churn, enabling proactive retention outreach.

### Data
- **Source**: IBM Telco Customer Churn dataset (~7,000 customers, 21 features)
- **Target**: Binary — did the customer churn? (~26% positive rate)
- **Challenge**: Class imbalance handled via SMOTE oversampling

### Feature Engineering
Key engineered features (see `src/features.py`):
- `charges_per_tenure` — monthly charges normalized by customer age
- `service_count` — number of add-on services subscribed
- `is_long_term_contract` — binary flag for 1/2-year contracts

### Modeling Pipeline
1. **Baseline**: Logistic Regression (AUC 0.76)
2. **Random Forest**: AUC 0.81
3. **XGBoost + tuning**: AUC 0.84 ✓ (selected)
4. **Explainability**: SHAP values for feature importance + individual predictions

### Key Findings (SHAP)
Top drivers of churn:
1. **Month-to-month contract** — strongest predictor of churn
2. **Short tenure** — customers in first 12 months are highest risk
3. **High monthly charges** — especially without long-term commitment
4. **No tech support / online security** — services reduce churn risk

---

## Business Impact

Applying model to a 10,000-customer base:
- Model identifies **76% of churners** before they leave
- Targeting top 30% of risk scores captures **~85% of true churners**
- At $500 average customer lifetime value, preventing 100 churns = **$50,000 retained revenue**

---

## Tech Stack

- **Python 3.10**
- **pandas / numpy** — data manipulation
- **scikit-learn** — preprocessing, baseline models, cross-validation
- **XGBoost** — gradient boosting classifier
- **imbalanced-learn** — SMOTE for class imbalance
- **SHAP** — model explainability
- **matplotlib / seaborn / plotly** — visualization

---

## Next Steps / Extensions
- [ ] Deploy model as a REST API (FastAPI + Docker)
- [ ] Add MLflow experiment tracking
- [ ] Automate retraining pipeline with Airflow
- [ ] A/B test retention intervention based on model scores

---

## Author
Built as part of a data science portfolio — demonstrating end-to-end ML for business problems.
