"""Customer churn risk app.  Run:  streamlit run app.py  (train first: python train.py)"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data import add_features

MODEL = Path(__file__).resolve().parent / "models" / "churn_model.joblib"
st.set_page_config(page_title="Bank Churn Risk", page_icon="🏦")
st.title("🏦 Customer Churn Risk")
if not MODEL.exists():
    st.error("Run `python train.py` first.")
    st.stop()
model = joblib.load(MODEL)

c1, c2 = st.columns(2)
with c1:
    geo = st.selectbox("Country", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.slider("Age", 18, 92, 42)
    tenure = st.slider("Tenure (years)", 0, 10, 5)
    score = st.slider("Credit score", 350, 850, 650)
with c2:
    balance = st.number_input("Balance ($)", 0, 260_000, 75_000, step=5_000)
    salary = st.number_input("Estimated salary ($)", 0, 200_000, 100_000, step=5_000)
    products = st.selectbox("Number of products", [1, 2, 3, 4])
    card = st.checkbox("Has credit card", True)
    active = st.checkbox("Active member", True)

row = add_features(pd.DataFrame([{
    "CreditScore": score, "Geography": geo, "Gender": gender, "Age": age, "Tenure": tenure, "Balance": balance,
    "NumOfProducts": products, "HasCrCard": int(card), "IsActiveMember": int(active), "EstimatedSalary": salary,
}]))
p = float(model.predict_proba(row)[0, 1])
st.metric("Churn probability", f"{p:.0%}")
if p >= 0.5:
    st.error("High risk: offer a retention call or product review.")
elif p >= 0.25:
    st.warning("Medium risk: include in the next engagement campaign.")
else:
    st.success("Low risk.")
