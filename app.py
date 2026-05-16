import streamlit as st
import joblib
import numpy as np
import os

# Set page style
st.set_page_config(page_title="ForestFire One", page_icon="🔥")

st.title("🔥 ForestFire One")
st.subheader("Real-Time Weather & Environmental Risk Predictor")
st.write("Adjust the environmental conditions below to see the real-time probability of a forest fire.")

# Load the model
# Make sure this path points to where your 02_train_model.py saved the .pkl file
model_path = "../models/final_weather_fire_model.pkl"

if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    # Fallback to local directory if not found in ../models
    if os.path.exists("final_weather_fire_model.pkl"):
        model = joblib.load("final_weather_fire_model.pkl")
    else:
        st.error(f"Model not found! Please make sure {model_path} exists.")
        st.stop()

# Create sliders for the user to input data
col1, col2 = st.columns(2)

with col1:
    st.markdown("### ☀️ Weather Conditions")
    temperature = st.slider("Temperature (°C) - Heat dries out fuel", 0.0, 50.0, 30.0)
    humidity = st.slider("Relative Humidity (%) - Moisture prevents fires", 0.0, 100.0, 40.0)
    wind_speed = st.slider("Wind Speed (km/h) - Supplies oxygen & spreads fire", 0.0, 100.0, 10.0)

with col2:
    st.markdown("### 🌲 Terrain & Vegetation")
    ndvi = st.slider("NDVI (Vegetation amount) - 0 is desert, 1 is dense forest", 0.0, 1.0, 0.4)
    st.info("💡 Note: The model evaluates fire risk based purely on climate physics and available fuel (No elevation).")

# Make Prediction
# Features MUST be in this exact order: ['ndvi', 'temperature', 'humidity', 'wind_speed']
input_features = np.array([[ndvi, temperature, humidity, wind_speed]])

if st.button("Predict Fire Risk", type="primary"):
    # Get probability of class 1 (Fire)
    risk_probability = model.predict_proba(input_features)[0][1] * 100
    
    st.markdown("---")
    if risk_probability > 75:
        st.error(f"🚨 EXTREME FIRE RISK: {risk_probability:.1f}%")
        st.write("Conditions are critically hot and dry. Any spark will cause a rapid fire.")
    elif risk_probability > 40:
        st.warning(f"⚠️ MODERATE FIRE RISK: {risk_probability:.1f}%")
        st.write("Conditions are dry. Fire is possible if ignited.")
    else:
        st.success(f"✅ LOW FIRE RISK: {risk_probability:.1f}%")
        st.write("The environment is too wet or cool to sustain a fire easily.")