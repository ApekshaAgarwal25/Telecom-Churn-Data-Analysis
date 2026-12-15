# Telecom Customer Churn Analysis

Exploratory data analysis and a baseline predictive model on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customer records from a telecom provider, used to understand what drives customers to leave and to predict churn risk.

## Objective

Identify the customer attributes most associated with churn (contract type, tenure, payment method, service subscriptions, demographics) and build a baseline classifier to predict which customers are at risk.

## Dataset

- **Source:** Kaggle — Telco Customer Churn
- **Size:** 7,043 rows × 21 columns
- **Target:** `Churn` (Yes/No)
- **Features:** demographics (gender, senior citizen, partner, dependents), account info (tenure, contract, payment method, monthly/total charges), and subscribed services (phone, internet, streaming, tech support, online security, etc.)

## What's in this repo

```
Telecom-Churn-Data-Analysis/
├── telecom_churn_analysis.ipynb   # Full EDA + baseline model, with narrative markdown
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## Approach

1. **Data cleaning** — fix the `TotalCharges` column (blank strings → 0, cast to float)
2. **Exploratory analysis** — churn distribution, and churn broken down by gender, senior citizen status, tenure, contract type, payment method, and service subscriptions
3. **Key insights** — summarized takeaways from the charts
4. **Baseline model** — one-hot encoding, train/test split, Logistic Regression, evaluated with a classification report, ROC AUC, confusion matrix, and feature importance

## Key Findings

Overall churn rate: **26.5%**

- Month-to-month contracts churn at **42.7%**, versus 11.3% (one-year) and 2.8% (two-year)
- Customers in their first 6 months churn at **52.9%**; after 48+ months only 9.5%
- Electronic check payers churn at **45.3%**, versus ~15-17% on automatic payments
- Senior citizens churn at 41.7% versus 23.6% for non-seniors
- Customers without Online Security or Tech Support churn at ~42%, versus ~15% for those with them

## Model Results (Logistic Regression baseline)

| Metric | Value |
|---|---|
| Accuracy | 81% |
| ROC AUC | 0.84 |
| Churn precision / recall | 0.66 / 0.57 |

## Tech Stack

Python · pandas · numpy · matplotlib · seaborn · scikit-learn

## How to Run

```bash
git clone https://github.com/ApekshaAgarwal25/Telecom-Churn-Data-Analysis
cd Telecom-Churn-Data-Analysis
pip install -r requirements.txt
jupyter notebook telecom_churn_analysis.ipynb
```

## Next Steps

- Compare against tree-based models (Random Forest, Gradient Boosting / XGBoost)
- Address class imbalance (`class_weight='balanced'` or SMOTE)
- Tune the classification threshold, since recall on churners typically matters more than raw accuracy for a retention use case

## Author

**Apeksha Agarwal** — 3rd-Year B.Tech (AI & ML), BIT Mesra · [GitHub](https://github.com/ApekshaAgarwal25)
