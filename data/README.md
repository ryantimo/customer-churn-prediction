# Data

## Source
Telco Customer Churn Dataset — Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Download
1. Create a Kaggle account
2. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv`
3. Place in this `/data` directory

## Schema (key columns)
| Column | Type | Description |
|--------|------|-------------|
| customerID | string | Unique identifier |
| tenure | int | Months with company |
| MonthlyCharges | float | Monthly bill |
| TotalCharges | float | Total billed |
| Churn | binary | Target — Yes/No |

## Notes
- ~7,000 rows, 21 features
- ~26% churn rate (class imbalance — handled via SMOTE in notebook 02)
- Raw data is NOT committed (see .gitignore)
