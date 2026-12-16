"""
Streamlit web app: enter a customer's details and get their churn risk.

Run:  streamlit run app.py
"""

import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.append("src")
from train import MODEL_PATH, main as train_model  # noqa: E402

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):  # first run: train the model
        train_model()
    return joblib.load(MODEL_PATH)


saved = load_model()
model, threshold = saved["model"], saved["threshold"]

st.title("📉 Customer Churn Predictor")
st.write("Fill in a telecom customer's details to see how likely they are to leave.")

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (months with the company)", 0, 72, 12)
    monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 70.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    senior = st.selectbox("Senior citizen", ["No", "Yes"])
    gender = st.selectbox("Gender", ["Female", "Male"])

with col2:
    partner = st.selectbox("Has partner", ["No", "Yes"])
    dependents = st.selectbox("Has dependents", ["No", "Yes"])
    phone = st.selectbox("Phone service", ["Yes", "No"])
    lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    extra = ["No", "Yes", "No internet service"]
    security = st.selectbox("Online security", extra)
    backup = st.selectbox("Online backup", extra)
    protection = st.selectbox("Device protection", extra)
    support = st.selectbox("Tech support", extra)
    tv = st.selectbox("Streaming TV", extra)
    movies = st.selectbox("Streaming movies", extra)

customer = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": senior, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
    "MultipleLines": lines, "InternetService": internet,
    "OnlineSecurity": security, "OnlineBackup": backup,
    "DeviceProtection": protection, "TechSupport": support,
    "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
    "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
}])

if st.button("Predict churn risk", type="primary"):
    prob = model.predict_proba(customer)[0, 1]
    st.metric("Churn probability", f"{prob:.0%}")
    if prob >= threshold:
        st.error("⚠️ High risk: this customer is likely to leave. "
                 "Consider a retention offer, like a discount on a longer contract.")
    else:
        st.success("✅ Low risk: this customer is likely to stay.")
    st.caption(f"Customers at or above {threshold:.0%} are flagged as high risk.")
