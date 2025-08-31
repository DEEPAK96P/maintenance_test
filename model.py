import streamlit as st
import numpy as np
import joblib

# Load the trained XGBoost model
model = joblib.load("xgb_failure_model.pkl")

# Streamlit App Title
st.title("🔧 Predictive Maintenance Dashboard")
st.markdown("Enter sensor values to predict if the machine is likely to fail.")

# Input fields for the 5 sensors
air_temp = st.number_input("Air Temperature [K]", value=300.0)
proc_temp = st.number_input("Process Temperature [K]", value=310.0)
rot_speed = st.number_input("Rotational Speed [rpm]", value=1500.0)
torque = st.number_input("Torque [Nm]", value=40.0)
tool_wear = st.number_input("Tool Wear [min]", value=60.0)

# Predict Button
if st.button("Predict Machine Failure"):
    # Create a NumPy array of the inputs
    input_data = np.array([[air_temp, proc_temp, rot_speed, torque, tool_wear]])

    # Predict class and probability
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]  # probability of failure

    # Show prediction and message
    st.write(f"🔍 **Failure Probability:** {prob:.2f}")
    if prediction == 1:
        st.error("⚠️ Machine likely to FAIL! Take immediate action.")
    else:
        st.success("✅ Machine is functioning normally.")


