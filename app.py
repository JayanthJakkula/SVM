import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ======================================
# Page Config
# ======================================
st.set_page_config(page_title="Smart Loan Approval System", page_icon="💳", layout="wide")

# ======================================
# Title & Description
# ======================================
st.title("💳 Smart Loan Approval System")
st.write(
    """
    **This system uses Support Vector Machines (SVM) to predict loan approval.**  
    Enter applicant details and check whether the loan is likely to be **Approved** or **Rejected**.
    """
)

# ======================================
# Load + Preprocess Dataset (Train Only)
# ======================================
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv("Loan_Prediction.csv")
    df.drop("Loan_ID", axis=1, inplace=True)

    # Fill missing categorical values
    cat_cols = ["Gender","Married","Dependents","Education","Self_Employed","Property_Area"]
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Fill missing numeric values
    num_cols = ["ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term","Credit_History"]
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fix Dependents
    df["Dependents"] = df["Dependents"].astype(str).str.strip()
    df["Dependents"] = df["Dependents"].replace("3+", "3")
    df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce")
    df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0]).astype(int)

    # Encode target
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    # One hot encoding
    df_encoded = pd.get_dummies(df, drop_first=True)

    X = df_encoded.drop("Loan_Status", axis=1)
    y = df_encoded["Loan_Status"]

    return df, X, y


# ======================================
# Train Models
# ======================================
@st.cache_resource
def train_models():
    raw_df, X, y = load_and_preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3 SVM models
    models = {
        "Linear SVM": SVC(kernel="linear", C=1.0, probability=True, random_state=42),
        "Polynomial SVM": SVC(kernel="poly", degree=3, C=1.0, gamma="scale", probability=True, random_state=42),
        "RBF SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    }

    # Fit all models
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)

    return raw_df, X.columns, scaler, models


raw_df, feature_columns, scaler, models = train_models()

# ======================================
# Sidebar Inputs
# ======================================
st.sidebar.header("🧾 Enter Applicant Details")

applicant_income = st.sidebar.number_input("Applicant Income", min_value=0.0, value=5000.0, step=500.0)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=0.0, value=150.0, step=10.0)

credit_history = st.sidebar.selectbox("Credit History", ["Yes", "No"])
credit_history_val = 1.0 if credit_history == "Yes" else 0.0

employment_status = st.sidebar.selectbox("Employment Status", ["No", "Yes"])   # Self_Employed
property_area = st.sidebar.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# ======================================
# Model Selection (Kernel Understanding)
# ======================================
st.sidebar.header("🧠 Model Selection")
selected_kernel = st.sidebar.radio(
    "Choose SVM Kernel:",
    ["Linear SVM", "Polynomial SVM", "RBF SVM"]
)

# ======================================
# Prepare Input for Prediction
# ======================================
def prepare_input():
    # defaults for required features not asked in UI
    # (because the dataset has many columns)
    sample = {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": 0,
        "Education": "Graduate",
        "Self_Employed": employment_status,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": 0.0,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": 360.0,
        "Credit_History": credit_history_val,
        "Property_Area": property_area
    }

    df_input = pd.DataFrame([sample])

    # One-hot encode like training
    df_input_encoded = pd.get_dummies(df_input, drop_first=True)

    # Align columns to training features
    df_input_encoded = df_input_encoded.reindex(columns=feature_columns, fill_value=0)

    return df_input_encoded


# ======================================
# Prediction Button
# ======================================
st.markdown("---")
st.subheader("✅ Check Loan Eligibility")

if st.button("Check Loan Eligibility"):
    input_data = prepare_input()
    input_scaled = scaler.transform(input_data)

    model = models[selected_kernel]
    pred = model.predict(input_scaled)[0]

    # Confidence (probability)
    proba = model.predict_proba(input_scaled)[0]
    confidence = float(np.max(proba)) * 100

    # Output Section
    if pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.info(f"Kernel Used: **{selected_kernel}**")
    st.write(f"Model Confidence: **{confidence:.2f}%**")

    # ======================================
    # Business Explanation (IMPORTANT)
    # ======================================
    st.markdown("### 📌 Business Explanation")
    if credit_history_val == 1 and applicant_income >= 4000:
        st.write("✅ Based on **good credit history** and **income pattern**, the applicant is likely to repay the loan.")
    elif credit_history_val == 0:
        st.write("❌ The applicant has **no/poor credit history**, so repayment risk is high.")
    else:
        st.write("⚠️ The decision is influenced by income, loan amount, and area patterns. Applicant may be risky.")
