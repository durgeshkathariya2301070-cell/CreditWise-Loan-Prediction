
import streamlit as st
import pandas as pd
import pickle

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="CreditWise Loan Prediction",
    page_icon="🏦",
    layout="wide"
)

# --------------------------------
# LOAD SAVED MODELS AND COMPONENTS
# --------------------------------

@st.cache_resource
def load_artifacts():
    with open("creditwise_artifacts.pkl", "rb") as file:
        return pickle.load(file)

artifacts = load_artifacts()

log_model = artifacts["logistic_model"]
knn_model = artifacts["knn_model"]
nb_model = artifacts["naive_bayes_model"]
scaler = artifacts["scaler"]
ohe = artifacts["ohe"]
feature_columns = artifacts["feature_columns"]

# --------------------------------
# CATEGORICAL COLUMN INFORMATION
# --------------------------------

categorical_cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

categories = dict(zip(categorical_cols, ohe.categories_))

# --------------------------------
# APP TITLE
# --------------------------------

st.title("🏦 CreditWise")
st.subheader("AI-Powered Loan Approval Prediction")

st.write(
    "Enter applicant information below to predict "
    "whether the loan is likely to be approved or rejected."
)

st.divider()

# --------------------------------
# APPLICANT INPUT FORM
# --------------------------------

with st.form("loan_prediction_form"):

    st.header("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=51
        )

        marital_status = st.selectbox(
            "Marital Status",
            categories["Marital_Status"].tolist()
        )

        dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            value=0,
            step=1
        )

        education = st.selectbox(
            "Education Level",
            ["Graduate", "Not Graduate"]
        )

    with col2:
        gender = st.selectbox(
            "Gender",
            categories["Gender"].tolist()
        )

    st.divider()

    st.header("2. Employment Information")

    col1, col2 = st.columns(2)

    with col1:
        employment_status = st.selectbox(
            "Employment Status",
            categories["Employment_Status"].tolist()
        )

    with col2:
        employer_category = st.selectbox(
            "Employer Category",
            categories["Employer_Category"].tolist()
        )

    st.divider()

    st.header("3. Financial Information")

    col1, col2 = st.columns(2)

    with col1:
        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0.0,
            value=17795.0
        )

        coapplicant_income = st.number_input(
            "Co-applicant Income",
            min_value=0.0,
            value=1387.0
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=0.0,
            value=637.0
        )

        dti_ratio = st.number_input(
            "DTI Ratio",
            min_value=0.0,
            value=0.53,
            format="%.4f"
        )

    with col2:
        existing_loans = st.number_input(
            "Existing Loans",
            min_value=0,
            value=4,
            step=1
        )

        savings = st.number_input(
            "Savings",
            min_value=0.0,
            value=19403.0
        )

        collateral_value = st.number_input(
            "Collateral Value",
            min_value=0.0,
            value=45638.0
        )

    st.divider()

    st.header("4. Loan Information")

    col1, col2 = st.columns(2)

    with col1:
        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=16619.0
        )

        loan_term = st.number_input(
            "Loan Term",
            min_value=1.0,
            value=84.0
        )

    with col2:
        loan_purpose = st.selectbox(
            "Loan Purpose",
            categories["Loan_Purpose"].tolist()
        )

        property_area = st.selectbox(
            "Property Area",
            categories["Property_Area"].tolist()
        )

    st.divider()

    st.header("5. Select Machine Learning Model")

    model_choice = st.selectbox(
        "Choose Prediction Model",
        [
            "Logistic Regression",
            "KNN",
            "Naive Bayes"
        ],
        index=0
    )

    if model_choice == "Logistic Regression":
        st.success(
            "⭐ Best Performing Model: Logistic Regression "
            "(87.5% test accuracy)"
        )

    predict_button = st.form_submit_button(
        "Predict Loan Approval",
        use_container_width=True
    )

# --------------------------------
# PREPROCESSING AND PREDICTION
# --------------------------------

if predict_button:

    # Education encoding
    education_encoded = {
        "Graduate": 0,
        "Not Graduate": 1
    }

    # Numerical features
    input_data = {
        "Applicant_Income": applicant_income,
        "Coapplicant_Income": coapplicant_income,
        "Age": age,
        "Dependents": dependents,
        "Existing_Loans": existing_loans,
        "Savings": savings,
        "Collateral_Value": collateral_value,
        "Loan_Amount": loan_amount,
        "Loan_Term": loan_term,
        "Education_Level": education_encoded[education],
        "DTI_Ratio_sq": dti_ratio ** 2,
        "Credit_Score_sq": credit_score ** 2
    }

    numerical_df = pd.DataFrame([input_data])

    # Categorical features
    categorical_data = pd.DataFrame([{
        "Employment_Status": employment_status,
        "Marital_Status": marital_status,
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Gender": gender,
        "Employer_Category": employer_category
    }])

    # One-Hot Encoding
    encoded_array = ohe.transform(categorical_data)

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=ohe.get_feature_names_out(categorical_cols)
    )

    # Combine features
    final_input = pd.concat(
        [numerical_df, encoded_df],
        axis=1
    )

    # Match training feature order
    final_input = final_input.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scaling
    scaled_input = scaler.transform(final_input)

    # Select model
    models = {
        "Logistic Regression": log_model,
        "KNN": knn_model,
        "Naive Bayes": nb_model
    }

    selected_model = models[model_choice]

    # Prediction
    prediction = selected_model.predict(scaled_input)[0]

    # Display result
    st.divider()
    st.header("Loan Prediction Result")

    if prediction == 1:
        st.success("✅ Loan Approved")
        st.write(
            "The selected model predicts that this "
            "applicant is likely to be eligible for loan approval."
        )
    else:
        st.error("❌ Loan Rejected")
        st.write(
            "The selected model predicts that this "
            "applicant is unlikely to be eligible for loan approval."
        )

    st.info(f"Selected Model: {model_choice}")

    # Prediction probabilities
    if hasattr(selected_model, "predict_proba"):

        probabilities = selected_model.predict_proba(scaled_input)[0]

        st.write("Prediction Confidence")

        probability_df = pd.DataFrame({
            "Result": ["Rejected", "Approved"],
            "Probability": probabilities
        })

        st.bar_chart(
            probability_df.set_index("Result")
        )

        st.caption(
            "These are model probabilities, not a guarantee "
            "of the actual loan decision."
        )

    st.caption(
        "This is an educational machine learning prediction, "
        "not an actual bank loan approval."
    )
