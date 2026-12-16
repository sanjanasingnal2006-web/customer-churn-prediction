# 📉 Customer Churn Prediction

Predicting which telecom customers are about to cancel their subscription, so the company can try to keep them before they leave.

Built with **Python, pandas, scikit-learn and Streamlit**. It includes data cleaning, EDA, a comparison of 3 models with cross-validation, decision-threshold tuning, feature importance, a web app, and automated tests that run on GitHub Actions.

## Problem

Getting a new customer costs much more than keeping an existing one. About **26.5%** of the customers in this dataset churned (left). If we can predict who is likely to leave, the company can target them with offers.

This is a **binary classification** problem: `Churn = 1` (left) or `0` (stayed).

## Dataset

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 19 features:
- **Account:** tenure, contract type, payment method, monthly and total charges
- **Services:** phone, internet, online security, tech support, streaming
- **Demographics:** gender, senior citizen, partner, dependents

**Cleaning done:** `TotalCharges` was stored as text and had 11 blanks (brand-new customers with 0 months tenure), so I converted it to a number and filled the blanks with 0.

## Key insights from EDA

| Churn by contract | Tenure of churned vs stayed |
|---|---|
| ![](images/churn_by_contract.png) | ![](images/tenure_distribution.png) |

- Customers on **month-to-month contracts** churn at **43%**, compared with 11% on 1-year and 3% on 2-year contracts.
- Churn is highest in the **first year**: 47% of customers with 12 months or less left, compared with 17% of those who stayed longer.

## Approach

1. **Preprocessing** in a scikit-learn `Pipeline`: one-hot encoding for categories and scaling for numbers, so the exact same steps run during training and in the app.
2. **Class imbalance:** used `class_weight="balanced"` so the models don't just predict "stays" for everyone.
3. **Model comparison** with stratified 5-fold cross-validation (ROC-AUC):

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** | **0.846** |
| Random Forest | 0.845 |
| Gradient Boosting | 0.834 |

   The simple Logistic Regression did as well as the tree models, so I kept it: it's faster and easier to explain.

4. **Threshold tuning:** instead of the default 0.5, I picked the cut-off (0.62) that gives the best F1 score on a validation split, keeping the test set untouched until the end.

## Results (held-out test set, 1,409 customers)

| Metric | Score |
|---|---|
| ROC-AUC | **0.84** |
| Recall (churners caught) | **69%** |
| Precision | 55% |
| F1 | 0.61 |

| ROC curve | Confusion matrix |
|---|---|
| ![](images/roc_curve.png) | ![](images/confusion_matrix.png) |

### What drives churn?

![](images/feature_importance.png)

**Tenure** is by far the strongest signal, followed by internet service type, monthly charges and contract type.

**Business takeaway:** focus retention on new, month-to-month, high-bill customers, for example by offering a discount for switching to a yearly contract.

## Project structure

```
├── app.py                  # Streamlit web app
├── src/train.py            # cleaning, EDA charts, training, evaluation
├── tests/test_model.py     # automated tests
├── data/telco_churn.csv    # dataset
├── models/metrics.json     # saved results
├── images/                 # charts used in this README
└── .github/workflows/ci.yml  # runs training + tests on every push
```

## How to run

```bash
pip install -r requirements.txt
python src/train.py        # trains the model and makes the charts
streamlit run app.py       # opens the web app in your browser
pytest                     # runs the tests
```

## Next steps

- Try XGBoost / LightGBM and hyperparameter search
- Add SHAP explanations for individual predictions
- Deploy the app on Streamlit Community Cloud
