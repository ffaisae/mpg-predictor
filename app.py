import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the "brain" (the model you downloaded from Colab)
# Make sure the file name matches exactly what you downloaded
model = joblib.load('mpg_model.pkl')

# 2. Set up the Website Header
st.set_page_config(page_title="Fuel Predictor", page_icon="🚗")
st.title("🚗 Car Fuel Efficiency Predictor")
st.markdown("Enter car specifications to estimate **Miles Per Gallon (MPG)**.")

st.divider()

# 3. Create the User Interface (Sliders and Inputs)
# We use columns to make it look organized
col1, col2 = st.columns(2)

with col1:
    cylinders = st.selectbox("Number of Cylinders", [3, 4, 5, 6, 8], index=1)
    displacement = st.slider("Engine Displacement (cu. in.)", 68.0, 455.0, 190.0)
    horsepower = st.slider("Horsepower", 46.0, 230.0, 105.0)

with col2:
    weight = st.number_input("Weight (lbs)", min_value=1500, max_value=6000, value=2800)
    acceleration = st.slider("Acceleration (0-60 mph in sec)", 8.0, 25.0, 15.5)

st.divider()

# 4. The Prediction Logic
if st.button("Calculate MPG", type="primary"):
    # We put the user's inputs into a list to give to the model
    # The order MUST match the features used in Colab:
    # [cylinders, displacement, horsepower, weight, acceleration]
    input_data = np.array([[cylinders, displacement, horsepower, weight, acceleration]])
    
    prediction = model.predict(input_data)
    
    # Display the result to the user
    st.balloons() # Just for fun!
    st.success(f"### Estimated Efficiency: {prediction[0]:.2f} MPG")
    
    st.info("Note: This prediction is based on a Linear Regression model trained on the Auto-MPG dataset.")