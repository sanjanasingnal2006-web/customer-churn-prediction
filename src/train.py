"""
Train and compare models for customer churn prediction.

Steps:
1. Load and clean the Telco Customer Churn data
2. Make charts for EDA (saved in images/)
3. Train 3 models and compare them with 5-fold cross validation
4. Pick the best model, tune its decision threshold, test it on held-out data
5. Save the final model to models/churn_model.joblib

Run from the project folder:  python src/train.py
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/telco_churn.csv"
MODEL_PATH = "models/churn_model.joblib"
METRICS_PATH = "models/metrics.json"
IMG_DIR = "images"
SEED = 42

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # TotalCharges is text in the raw file; 11 new customers have a blank value
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)  # tenure 0 -> nothing paid yet

    # SeniorCitizen is 0/1 but it is really a Yes/No category
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["customerID"])
    return df


def make_eda_charts(df):
    os.makedirs(IMG_DIR, exist_ok=True)

    # 1. Churn rate by contract type
    rate = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False) * 100
    plt.figure(figsize=(6, 4))
    plt.bar(rate.index, rate.values, color="#4C72B0")
    plt.ylabel("Churn rate (%)")
    plt.title("Churn rate by contract type")
    for i, v in enumerate(rate.values):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/churn_by_contract.png", dpi=120)
    plt.close()

    # 2. Tenure distribution for churned vs stayed customers
    plt.figure(figsize=(6, 4))
    plt.hist(df[df.Churn == 0]["tenure"], bins=30, alpha=0.6, label="Stayed")
    plt.hist(df[df.Churn == 1]["tenure"], bins=30, alpha=0.6, label="Churned")
    plt.xlabel("Tenure (months)")
    plt.ylabel("Customers")
    plt.title("Customers who churn are mostly new")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/tenure_distribution.png", dpi=120)
    plt.close()


def build_pipeline(model, scale_numbers=True):
    num_step = StandardScaler() if scale_numbers else "passthrough"
    preprocess = ColumnTransformer([
        ("num", num_step, NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def get_models():
    # class_weight="balanced" because only ~27% of customers churn
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                   class_weight="balanced", random_state=SEED, n_jobs=-1),
            scale_numbers=False),
        "Gradient Boosting": build_pipeline(
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                           class_weight="balanced", random_state=SEED),
            scale_numbers=False),
    }


def best_threshold(y_true, probs):
    """Try thresholds from 0.2 to 0.8 and keep the one with the best F1 score."""
    best_t, best_f1 = 0.5, 0
    for t in np.arange(0.2, 0.81, 0.01):
        f1 = f1_score(y_true, (probs >= t).astype(int))
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return round(float(best_t), 2)


def main():
    df = load_data()
    print(f"Loaded {len(df)} customers, churn rate = {df.Churn.mean():.1%}")
    make_eda_charts(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # 80% train, 20% test. stratify keeps the same churn rate in both parts
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Compare models with 5-fold cross validation on the training data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    print("\nCross-validation ROC-AUC (5 folds):")
    for name, pipe in get_models().items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_results[name] = round(float(scores.mean()), 4)
        print(f"  {name:20s} {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(cv_results, key=cv_results.get)
    print(f"\nBest model: {best_name}")

    # Tune the threshold on a validation split taken from the training data,
    # so the test set stays untouched until the very end
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)
    val_model = get_models()[best_name].fit(X_tr, y_tr)
    threshold = best_threshold(y_val, val_model.predict_proba(X_val)[:, 1])
    print(f"Chosen threshold: {threshold}")

    # Retrain on all training data and evaluate on the test set
    model = get_models()[best_name].fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    metrics = {
        "best_model": best_name,
        "threshold": threshold,
        "cv_roc_auc": cv_results,
        "test_roc_auc": round(roc_auc_score(y_test, probs), 4),
        "test_recall": round(recall_score(y_test, preds), 4),
        "test_precision": round(precision_score(y_test, preds), 4),
        "test_f1": round(f1_score(y_test, preds), 4),
    }
    print("\nTest set results:")
    for k in ["test_roc_auc", "test_recall", "test_precision", "test_f1"]:
        print(f"  {k:15s} {metrics[k]}")

    # Charts for the final model
    RocCurveDisplay.from_predictions(y_test, probs, name=best_name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("ROC curve (test set)")
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/roc_curve.png", dpi=120)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["Stayed", "Churned"], cmap="Blues")
    plt.title(f"Confusion matrix (threshold = {threshold})")
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/confusion_matrix.png", dpi=120)
    plt.close()

    # Which features matter most? (shuffle each column and see how much AUC drops)
    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()[-10:]
    plt.figure(figsize=(6, 4.5))
    plt.barh(imp.index, imp.values, color="#55A868")
    plt.xlabel("Drop in ROC-AUC when shuffled")
    plt.title("Top 10 most important features")
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/feature_importance.png", dpi=120)
    plt.close()
    metrics["top_features"] = list(imp.index[::-1][:5])

    # Save the model + threshold together so the app uses the same setting
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved model to {MODEL_PATH} and metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
