import os
import joblib
import pandas as pd
from datetime import date

# PATHS
 
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR,"best_model.pkl")
TARGET_ENCODER_PATH = os.path.join(MODEL_DIR,"target_encoder.pkl")
WEATHER_ENCODER_PATH = os.path.join(MODEL_DIR,"weather_encoder.pkl")
ROAD_ENCODER_PATH = os.path.join(MODEL_DIR,"road_encoder.pkl")
TRAFFIC_ENCODER_PATH = os.path.join(MODEL_DIR,"traffic_encoder.pkl")

# LOAD MODELS
 
#print("\nLoading Model...")
model = joblib.load(MODEL_PATH)
target_encoder = joblib.load(TARGET_ENCODER_PATH)
weather_encoder = joblib.load(WEATHER_ENCODER_PATH)
road_encoder = joblib.load(ROAD_ENCODER_PATH)
traffic_encoder = joblib.load(TRAFFIC_ENCODER_PATH)
#print("Model Loaded Successfully!")

# LOOP
 
while True:
    print("      TRAFFIC ACCIDENT RISK PREDICTOR")

    # Temperature
    
    temperature = float(input("Temperature (°C): "))
    
    # Weather
    
    print("\nWeather Options")
    for item in weather_encoder.classes_:
        print("-", item)
    weather = input("\nWeather: ").strip().title()
    while weather not in weather_encoder.classes_:
        print("Invalid Weather!")
        weather = input("Enter Again: ").strip().title()
    weather = weather_encoder.transform([weather])[0]
    
    # Visibility
    
    visibility = float(input("\nVisibility (meters): "))
    
    # Road Condition
    
    print("\nRoad Condition Options")
    for item in road_encoder.classes_:
        print("-", item)
    road = input("\nRoad Condition: ").strip()
    while road not in road_encoder.classes_:
        print("Invalid Road Condition!")
        road = input("Enter Again: ").strip()
    road = road_encoder.transform([road])[0]
    
    # Traffic Density
    
    print("\nTraffic Density Options")
    for item in traffic_encoder.classes_:
        print("-", item)
    traffic = input("\nTraffic Density: ").strip()
    while traffic not in traffic_encoder.classes_:
        print("Invalid Traffic Density!")
        traffic = input("Enter Again: ").strip()
    traffic = traffic_encoder.transform([traffic])[0]
    
    # Date

    month = int(input("\nMonth (1-12): "))
    day = int(input("Day (1-31): "))
    hour = int(input("Hour (0-23): "))

    # AUTOMATIC FEATURES
    
    year = 2025
    weekday = date(year,month,day).weekday()
    is_weekend = int(weekday >= 5)
    rush_hour = int((7 <= hour <= 9)or(16 <= hour <= 19))

    # CREATE INPUT DATAFRAME

    user_data = pd.DataFrame({
        "Temperature":[temperature],
        "Weather":[weather],
        "Visibility":[visibility],
        "Road_Condition":[road],
        "Traffic_Density":[traffic],
        "Month":[month],
        "Day":[day],
        "Hour":[hour],
        "Day_of_Week":[weekday],
        "Is_Weekend":[is_weekend],
        "Rush_Hour":[rush_hour]
    })

    # PREDICTION

    prediction = model.predict(user_data)
    risk = target_encoder.inverse_transform(prediction)[0]

    if risk == "Low":
        print("LOW RISK")
    elif risk == "Medium":
        print("MEDIUM RISK")
    else:
        print("HIGH RISK")

    again = input(
        "\nPredict Again? (Y/N): "
    ).upper()
    if again != "Y":
        print("\nThank You!")
        break