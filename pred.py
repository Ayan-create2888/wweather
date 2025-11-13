import streamlit as st
import joblib
import numpy as np
import pandas as pd


# Page config
st.set_page_config(page_title="Weather Classification Predictor", page_icon="🌤️")

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('weather_classification_pipeline.pkl')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}. Ensure 'weather_classification_pipeline.pkl' is in the repo root.")
        return None

model = load_model()
if model is None:
    st.stop()

# Mapping for weather classes (reverse of your encoding)
weather_mapping = {0: "Clear", 1: "Rain", 2: "Snow", 3: "Fog", 4: "Other", 5: "Cloudy"}

# Title and description
st.title("🌤️ Weather Classification Predictor")
st.write("Enter weather parameters below to predict the weather condition using a trained Random Forest model.")

# Input fields for features
st.subheader("Input Weather Features")
col1, col2 = st.columns(2)

with col1:
    temp_c = st.number_input("Temperature (°C)", value=20.0, step=0.1)
    dew_point_temp_c = st.number_input("Dew Point Temperature (°C)", value=10.0, step=0.1)
    rel_hum_pct = st.number_input("Relative Humidity (%)", value=50.0, step=0.1, min_value=0.0, max_value=100.0)

with col2:
    wind_speed_kmh = st.number_input("Wind Speed (km/h)", value=10.0, step=0.1, min_value=0.0)
    visibility_km = st.number_input("Visibility (km)", value=25.0, step=0.1, min_value=0.0)
    press_kpa = st.number_input("Pressure (kPa)", value=101.3, step=0.01, min_value=90.0, max_value=110.0)

# Prediction button
if st.button("Predict Weather"):
    try:
        # Prepare input as numpy array (6 features)
        input_data = np.array([[temp_c, dew_point_temp_c, rel_hum_pct, wind_speed_kmh, visibility_km, press_kpa]])
        
        # Predict class and probabilities
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        # Map prediction to weather label
        predicted_weather = weather_mapping.get(prediction, "Unknown")
        
        # Display results
        st.success(f"### 🌟 Predicted Weather: **{predicted_weather}**")
        st.write(f"**Prediction Confidence:** {probabilities[prediction] * 100:.2f}%")
        
        # Show probabilities for all classes
        st.subheader("Prediction Probabilities")
        prob_df = pd.DataFrame({
            "Weather Class": list(weather_mapping.values()),
            "Probability (%)": [prob * 100 for prob in probabilities]
        })
        st.table(prob_df)
        
    except Exception as e:
        st.error(f"Error during prediction: {e}. Check your inputs.")

# Footer
st.write("---")
st.write("Model trained on weather data using Random Forest. For best results, use realistic values.")
