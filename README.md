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

- Month-to-month contracts churn far more than 1-/2-year contracts
- Churn is heavily concentrated in customers' first few months (low tenure)
- Customers paying by electronic check churn more than those on automatic payment methods
- Customers without add-on services (Online Security, Tech Support) churn more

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
