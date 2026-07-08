import os
import joblib
import pandas as pd
import streamlit as st
from datetime import date

# PAGE CONFIG

st.set_page_config(
    page_title="Traffic Accident Risk Prediction",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Accident Risk Prediction")
st.markdown(
"""
Predict the accident risk level based on
traffic, weather and environmental conditions.
"""
)

# LOAD MODEL

MODEL_DIR = "models"
model = joblib.load(os.path.join(MODEL_DIR,"best_model.pkl"))
target_encoder = joblib.load(os.path.join(MODEL_DIR,"target_encoder.pkl"))
weather_encoder = joblib.load(os.path.join(MODEL_DIR,"weather_encoder.pkl"))
road_encoder = joblib.load(os.path.join(MODEL_DIR,"road_encoder.pkl"))
traffic_encoder = joblib.load(os.path.join(MODEL_DIR,"traffic_encoder.pkl"))
st.sidebar.header("Input Parameters")

temperature = st.sidebar.slider(
    "Temperature (°C)",
    -20.0,
    50.0,
    25.0
)
weather = st.sidebar.selectbox(
    "Weather",
    weather_encoder.classes_
)
visibility = st.sidebar.number_input(
    "Visibility (meters)",
    min_value=0,
    max_value=100000,
    value=8000,
    step=100,
    help="Enter visibility in meters (e.g., 500, 2500, 10000)"
)
road = st.sidebar.selectbox(
    "Road Condition",
    road_encoder.classes_
)
traffic = st.sidebar.selectbox(
    "Traffic Density",
    traffic_encoder.classes_
)
month = st.sidebar.selectbox(
    "Month",
    list(range(1,13))
)
day = st.sidebar.number_input(
    "Day",
    1,
    31,
    15
)
hour = st.sidebar.slider(
    "Hour",
    0,
    23,
    12
)
predict = st.sidebar.button(
    "🚀 Predict Risk"
)

# ==========================================================
# PREDICTION
# ==========================================================

if predict:

    # ------------------------------------------------------
    # Encode Inputs
    # ------------------------------------------------------

    weather_encoded = weather_encoder.transform([weather])[0]
    road_encoded = road_encoder.transform([road])[0]
    traffic_encoded = traffic_encoder.transform([traffic])[0]

    # ------------------------------------------------------
    # Validate Date
    # ------------------------------------------------------

    year = 2025

    try:
        weekday = date(year, month, int(day)).weekday()

    except ValueError:

        st.error("❌ Invalid Date! Please enter a valid day for the selected month.")

        st.stop()

    # ------------------------------------------------------
    # Automatic Features
    # ------------------------------------------------------

    is_weekend = int(weekday >= 5)

    rush_hour = int(
        (7 <= hour <= 9) or
        (16 <= hour <= 19)
    )

    # ------------------------------------------------------
    # Create DataFrame
    # ------------------------------------------------------

    user_data = pd.DataFrame({

        "Temperature": [temperature],

        "Weather": [weather_encoded],

        "Visibility": [visibility],

        "Road_Condition": [road_encoded],

        "Traffic_Density": [traffic_encoded],

        "Month": [month],

        "Day": [int(day)],

        "Hour": [hour],

        "Day_of_Week": [weekday],

        "Is_Weekend": [is_weekend],

        "Rush_Hour": [rush_hour]

    })

    # ------------------------------------------------------
    # Prediction
    # ------------------------------------------------------

    prediction = model.predict(user_data)

    probabilities = model.predict_proba(user_data)

    risk = target_encoder.inverse_transform(prediction)[0]

    confidence = probabilities.max() * 100

    # ======================================================
    # RESULTS
    # ======================================================

    st.divider()

    st.subheader("🎯 Prediction Result")

    if risk == "Low":

        st.success("🟢 LOW RISK")

    elif risk == "Medium":

        st.warning("🟡 MEDIUM RISK")

    else:

        st.error("🔴 HIGH RISK")

    # ------------------------------------------------------
    # Confidence
    # ------------------------------------------------------

    st.metric(
        label="Prediction Confidence",
        value=f"{confidence:.2f}%"
    )

    st.progress(confidence / 100)

    # ------------------------------------------------------
    # Probabilities
    # ------------------------------------------------------

    st.subheader("📊 Risk Probabilities")

    probability_df = pd.DataFrame({

        "Risk Level": target_encoder.classes_,

        "Probability (%)": (probabilities[0] * 100).round(2)

    })

    probability_df = probability_df.sort_values(
        by="Probability (%)",
        ascending=False
    )

    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        probability_df.set_index("Risk Level")
    )

    # ------------------------------------------------------
    # User Input Summary
    # ------------------------------------------------------

    st.subheader("📋 Input Summary")

    summary = pd.DataFrame({

        "Feature": [

            "Temperature",

            "Weather",

            "Visibility",

            "Road Condition",

            "Traffic Density",

            "Month",

            "Day",

            "Hour",

            "Weekend",

            "Rush Hour"

        ],

        "Value": [

            f"{temperature:.1f} °C",

            weather,

            f"{visibility} m",

            road,

            traffic,

            month,

            int(day),

            f"{hour}:00",

            "Yes" if is_weekend else "No",

            "Yes" if rush_hour else "No"

        ]

    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------
    # Risk Factors
    # ------------------------------------------------------

    st.subheader("⚠ Detected Risk Factors")

    factors = []

    if weather in ["Rain", "Snow", "Fog"]:
        factors.append(f"🌧 Weather: {weather}")

    if visibility < 3000:
        factors.append("👀 Low Visibility")

    if road != "Dry":
        factors.append(f"🛣 Road Condition: {road}")

    if traffic in ["High", "Very High"]:
        factors.append(f"🚗 Traffic Density: {traffic}")

    if rush_hour:
        factors.append("🚦 Rush Hour")

    if temperature <= 0:
        factors.append("🥶 Very Low Temperature")

    if temperature >= 35:
        factors.append("🌡 High Temperature")

    if len(factors) == 0:

        st.success("✅ No major risk factors detected.")

    else:

        for factor in factors:

            st.write(factor)