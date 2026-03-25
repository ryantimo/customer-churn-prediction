# Customer Churn Prediction

End-to-end machine learning project predicting telecom customer churn using XGBoost with SHAP explainability — including a production REST API, MLflow experiment tracking, Airflow retraining pipeline, and A/B test framework.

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
├── Dockerfile                        # Containerised FastAPI service
├── docker-compose.yml                # API + MLflow server
├── docker-compose.airflow.yml        # Airflow + Postgres + MLflow stack
├── notebooks/
│   ├── 01_eda.py                     # Exploratory data analysis
│   ├── 02_preprocessing.py           # Feature engineering + SMOTE
│   ├── 03_modeling.py                # Model training + comparison
│   ├── 04_evaluation.py              # SHAP explainability + business framing
│   └── 05_ab_testing.py              # A/B test simulation + significance analysis
├── src/
│   ├── __init__.py
│   ├── features.py                   # Feature engineering functions
│   ├── model.py                      # Training, evaluation, MLflow logging
│   ├── visualize.py                  # Reusable plot functions
│   └── ab_test.py                    # A/B assignment, z-test, power analysis
├── api/
│   ├── main.py                       # FastAPI app (POST /predict, /predict/batch)
│   └── schemas.py                    # Pydantic request/response models
├── dags/
│   └── churn_retrain_dag.py          # Airflow DAG: daily retraining pipeline
├── data/
│   └── README.md                     # Download instructions (data not committed)
├── models/                           # Saved model artifacts (not committed)
├── reports/
│   └── summary.md                    # Business-facing findings
└── tests/
    └── test_features.py              # Unit tests for feature pipeline
```

---

## Quickstart

```bash
# Clone the repo
git clone https://github.com/ryantimo/customer-churn-prediction.git
cd customer-churn-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download data (see data/README.md), then run notebooks in order
jupyter notebook notebooks/
```

Run notebooks in order: `01` → `02` → `03` → `04`

---

## REST API (FastAPI + Docker)

```bash
# Start API + MLflow tracking server
docker-compose up

# API docs:    http://localhost:8000/docs
# MLflow UI:  http://localhost:5000
```

**Predict churn for a customer:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customerID": "7590-VHVEG",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

Response:
```json
{
  "customer_id": "7590-VHVEG",
  "churn_probability": 0.7341,
  "risk_tier": "High Risk",
  "will_churn": true
}
```

---

## MLflow Experiment Tracking

```python
from src.model import train_with_mlflow

results = train_with_mlflow(
    X_train, y_train, X_val, y_val, X_test, y_test,
    experiment_name="churn-prediction",
)
# Logs params, val_auc, test_auc, precision, recall, F1, and model artifact
```

```bash
# View experiment runs in the browser
mlflow ui  # → http://localhost:5000
```

---

## Airflow Retraining Pipeline

```bash
# Start full stack (Airflow + Postgres + MLflow)
docker-compose -f docker-compose.airflow.yml up

# Airflow UI: http://localhost:8080  (admin / admin)
# Trigger manually or runs daily on schedule
```

DAG: `load_data >> preprocess >> train >> evaluate >> register_model`
- Blocks promotion if test AUC < 0.80
- Auto-registers best model to MLflow Model Registry

---

## A/B Test Framework

```python
from src.ab_test import assign_groups, flag_for_intervention, run_significance_test, sample_size_required

# How many customers needed to detect a 10% lift?
n = sample_size_required(baseline_rate=0.26, min_detectable_lift=0.10)

# Assign groups and flag who gets the retention offer
df = assign_groups(df, id_col="customerID")
df = flag_for_intervention(df, churn_prob_col="churn_probability", threshold=0.5)

# After 30 days — test for significance
results = run_significance_test(df, outcome_col="churned_30d")
# → { lift, p_value, significant, ... }
```

See `notebooks/05_ab_testing.py` for the full simulation and business impact analysis.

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
- `is_high_value` — binary flag for above-median monthly charges
- `is_early_tenure` — flag for customers in first 12 months (highest risk window)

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

| Layer | Tools |
|---|---|
| ML | XGBoost, scikit-learn, imbalanced-learn, SHAP |
| Data | pandas, numpy |
| API | FastAPI, uvicorn, Pydantic |
| Tracking | MLflow |
| Orchestration | Apache Airflow |
| Containers | Docker, Docker Compose |
| Viz | matplotlib, seaborn, plotly |
| Language | Python 3.10 |

---

## Author
Built as part of a data science portfolio — demonstrating end-to-end ML engineering for business problems.
