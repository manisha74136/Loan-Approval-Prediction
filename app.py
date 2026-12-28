
import streamlit as st
import pandas as pd
import pickle
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)

# LOAD MODEL
@st.cache_resource
def load_model():
    with open("models/loan_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# HEADER
st.title("🏦 Loan Approval Prediction System")

st.markdown(
    "### Intelligent Machine Learning Based Loan Assessment"
)

st.write(
    "Enter applicant details to explore the model's "
    "loan approval prediction."
)

st.warning(
    "Educational project only. This model must not be "
    "used to make real lending decisions."
)

st.divider()

# SIDEBAR
st.sidebar.title("About the Project")
st.sidebar.write(
    "This application uses machine learning to predict "
    "loan approval outcomes from applicant information."
)

st.sidebar.info(
    "Algorithms explored: Logistic Regression, "
    "Decision Tree and Random Forest."
)

# INPUT FORM
st.subheader("Applicant Information")

with st.form("loan_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        married = st.selectbox(
            "Marital Status", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Number of Dependents", ["0", "1", "2", "3+"]
        )

        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed", ["Yes", "No"]
        )

    with col2:
        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0,
            value=2000
        )

        loan_amount = st.number_input(
            "Loan Amount (in thousands)",
            min_value=0,
            value=150
        )

        loan_term = st.selectbox(
            "Loan Term (months)",
            [360, 180, 120, 84, 60, 36, 12]
        )

        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x: (
                "Available / Good" if x == 1.0
                else "Not Available / Poor"
            )
        )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

    submitted = st.form_submit_button(
        "Predict Loan Status",
        use_container_width=True
    )

# PREDICTION
if submitted:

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

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Results")

    if prediction == 1:
        st.success("Predicted Outcome: Loan Approved")
    else:
        st.error("Predicted Outcome: Loan Not Approved")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model-estimated approval probability",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Model-estimated rejection probability",
            f"{(1 - probability) * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "These probabilities are model outputs, not "
        "verified real-world probabilities or guarantees."
    )

# MODEL EXPLANATION SECTION
st.divider()
st.subheader("Understanding the Model")

st.write(
    "The project also includes SHAP-based feature "
    "explanations to help examine which inputs influence "
    "predictions."
)

if os.path.exists("graphs/shap_feature_importance.png"):
    st.image(
        "graphs/shap_feature_importance.png",
        caption="SHAP Feature Importance",
        use_container_width=True
    )
else:
    st.info("Run explain_model.py to generate SHAP explanations.")

st.divider()

st.caption(
    "Developed as an educational machine learning project. "
    "Not intended for actual credit or lending decisions."
)
