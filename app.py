import streamlit as st
import joblib
import numpy as np

model = joblib.load("churn_prediction_model.pkl")

st.title("Customer Churn Prediction App")
st.write("Enter customer details to predict churn.")

gender = st.selectbox("Gender", ["Male", "Female"])
senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.selectbox("Has Partner?", ["No", "Yes"])
dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, step=1.0)
total_charges = st.number_input("Total Charges", min_value=0.0, step=1.0)

gender = 1 if gender == "Male" else 0
senior_citizen = 1 if senior_citizen == "Yes" else 0
partner = 1 if partner == "Yes" else 0
dependents = 1 if dependents == "Yes" else 0

if st.button("Predict Churn"):
    features = np.array([[gender, senior_citizen, partner, dependents, tenure, monthly_charges, total_charges]])
    prediction = model.predict(features)
    result = "Churn" if prediction[0] == 1 else "No Churn"
    st.write(f"**Prediction:** {result}")
