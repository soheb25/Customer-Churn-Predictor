import streamlit as st  
import pandas as pd
import numpy as np
import joblib

# Load the trained model and feature list
model_data = joblib.load('churn_model.pkl')
model = model_data['model']
features = model_data['features']

# Page config
st.set_page_config(page_title="Churn Predictor", page_icon="📉")
st.title("📞 Telco Customer Churn Predictor")
st.markdown("Will your customer stay or leave? Tweak the parameters below to find out!")

# Sidebar for inputs
st.sidebar.header("Customer Profile")

# Top features from our EDA 
tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12, help="How long they have been a customer")
monthly_charges = st.sidebar.number_input("Monthly Charges ($)", 18.0, 120.0, 50.0)
total_charges = st.sidebar.number_input("Total Charges ($)", 18.0, 8000.0, 500.0)

st.sidebar.markdown("---")
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# Create a dictionary of the user's inputs
input_dict = {
    'tenure': tenure,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'Contract_One year': 1 if contract == 'One year' else 0,
    'Contract_Two year': 1 if contract == 'Two year' else 0,
    'InternetService_Fiber optic': 1 if internet == 'Fiber optic' else 0,
    'InternetService_No': 1 if internet == 'No' else 0,
    # We set default average values for some other columns so the model doesn't break
    'PaperlessBilling': 1,
    'SeniorCitizen': 0 
}

# Create a DataFrame for the model, filling all other missing one-hot encoded columns with 0
input_df = pd.DataFrame([input_dict])
input_df = input_df.reindex(columns=features, fill_value=0)

st.markdown("### Customer Prediction Results")

# Prediction button
if st.button("Predict Churn Risk", type="primary"):
    with st.spinner('Analyzing customer profile...'):
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        
        st.write("")
        if prediction == 1:
            st.error(f"⚠️ **High Risk of Churn!** (Probability: {probabilities[1]:.1%})")
            st.markdown("> **Action Required:** This customer is highly likely to leave. Consider offering a retention discount or attempting to upgrade them to a 1-year contract.")
        else:
            st.success(f"✅ **Safe (Likely to Stay!)** (Probability: {probabilities[0]:.1%})")
            st.markdown("> **Customer Status:** This customer shows healthy retention signals.")

st.markdown("---")
st.markdown("### How this works")
st.markdown("This application uses a Machine Learning `RandomForestClassifier` trained on historical telecom data. By analyzing factors like contract length, monthly costs, and tenure, it predicts the likelihood of a subscription cancellation.")
