import streamlit as st
import joblib
import numpy as np

# Model aur Scaler ko load karo
model = joblib.load('myLogisticmodel.pkl')
scaler = joblib.load('scaler.pkl')

st.title("🫀 Disease Prediction Web App")
st.write("Enter patient details to predict health status.")

age = st.number_input("Age", min_value=1, max_value=120, value=30)
symptom_severity = st.slider("Symptom Severity Score", min_value=1, max_value=10, value=5)
cholesterol = st.number_input("Cholesterol Level", min_value=50, max_value=500, value=200)
gender = st.selectbox("Gender", ["Male", "Female"])

if st.button("Predict Status"):
    gender_male = 1 if gender == "Male" else 0
    numerical_features = np.array([[age, symptom_severity, cholesterol]])
    scaled_numerical = scaler.transform(numerical_features)
    
    final_features = np.array([[scaled_numerical[0][0], scaled_numerical[0][1], scaled_numerical[0][2], gender_male]])
    prediction = model.predict(final_features)
    
    if prediction[0] == 1:
        st.error("⚠️ Warning: High probability of Disease!")
    else:
        st.success("✅ Patient is Healthy.")
