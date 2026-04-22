import streamlit as st
import pandas as pd
import joblib

# Load model and columns
model = joblib.load('employee_attrition_model.pkl')
columns = joblib.load('model_columns.pkl')

# App title
st.title("🏢 Employee Attrition Predictor")
st.write("Fill in the employee details below to predict if they will leave the company.")

# Input fields
st.sidebar.header("Employee Details")

age = st.sidebar.slider("Age", 18, 60, 30)
monthly_income = st.sidebar.slider("Monthly Income", 1000, 20000, 5000)
overtime = st.sidebar.selectbox("OverTime", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
distance = st.sidebar.slider("Distance From Home (km)", 1, 30, 10)
years_company = st.sidebar.slider("Years at Company", 0, 40, 5)
job_satisfaction = st.sidebar.slider("Job Satisfaction (1-4)", 1, 4, 3)
work_life = st.sidebar.slider("Work Life Balance (1-4)", 1, 4, 3)
environment = st.sidebar.slider("Environment Satisfaction (1-4)", 1, 4, 3)
num_companies = st.sidebar.slider("Number of Companies Worked", 0, 10, 2)
total_working = st.sidebar.slider("Total Working Years", 0, 40, 10)

# Create input dataframe with all columns set to 0
input_dict = {col: 0 for col in columns}

# Fill in the values user entered
input_dict['Age'] = age
input_dict['MonthlyIncome'] = monthly_income
input_dict['OverTime'] = overtime
input_dict['DistanceFromHome'] = distance
input_dict['YearsAtCompany'] = years_company
input_dict['JobSatisfaction'] = job_satisfaction
input_dict['WorkLifeBalance'] = work_life
input_dict['EnvironmentSatisfaction'] = environment
input_dict['NumCompaniesWorked'] = num_companies
input_dict['TotalWorkingYears'] = total_working

input_df = pd.DataFrame([input_dict])

# Predict button
if st.button("🔍 Predict"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result:")

    if prediction == 1:
        st.error("⚠️ This employee is LIKELY TO LEAVE the company!")
        st.write(f"Probability of leaving: **{round(probability[1]*100, 2)}%**")
    else:
        st.success("✅ This employee is LIKELY TO STAY in the company!")
        st.write(f"Probability of staying: **{round(probability[0]*100, 2)}%**")