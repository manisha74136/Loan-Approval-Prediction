
import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("models/loan_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# Website title
st.title("🏦 Loan Approval Prediction System")

st.write(
    "Enter applicant details below to predict loan approval."
)

# Input fields
gender = st.selectbox("Gender", ["Male", "Female"])

married = st.selectbox("Married", ["Yes", "No"])

dependents = st.selectbox(
    "Number of Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0,
    value=5000
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0,
    value=0
)

loan_amount = st.number_input(
    "Loan Amount (in thousands)",
    min_value=0,
    value=150
)

loan_term = st.selectbox(
    "Loan Amount Term (months)",
    [360, 180, 120, 240, 300, 84, 60, 36, 12]
)

credit_history = st.selectbox(
    "Credit History",
    [1.0, 0.0]
)

property_area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

# Prediction button
if st.button("Predict Loan Status"):

    # Prepare applicant information
    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    # Apply same one-hot encoding as training
    input_data = pd.get_dummies(input_data, drop_first=True)

    # Match training columns
    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # Predict
    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Loan Approved! 🎉")
    else:
        st.error("Loan Not Approved")

    st.caption(
        "This is an educational prediction based on a trained model, "
        "not an actual bank lending decision."
    )
