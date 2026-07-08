import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# PATHS

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

INPUT_FILE = os.path.join(DATA_DIR,"final_dataset.csv")

OUTPUT_FILE = os.path.join(DATA_DIR,"final_dataset_cleaned.csv")

# LOAD DATASET

#print("\nLoading Dataset...")
df = pd.read_csv(INPUT_FILE)
#print("Dataset Loaded Successfully!")
print(df.shape)

# TEMPERATURE TO CELSIUS
 
print("\nConverting Temperature...")
metro_mask = df["Temperature"] > 150

df.loc[metro_mask, "Temperature"] = (df.loc[metro_mask, "Temperature"] - 273.15)

df.loc[~metro_mask, "Temperature"] = ((df.loc[~metro_mask, "Temperature"] - 32)* 5 / 9)

df["Temperature"] = df["Temperature"].round(2)

print(df["Temperature"].head())

# CONVERT VISIBILITY TO METERS
 
print("\nConverting Visibility...")
mile_mask = (
    df["Visibility"].notna()) & (df["Visibility"] < 100)

df.loc[mile_mask, "Visibility"] = (df.loc[mile_mask, "Visibility"] * 1609.34)

df["Visibility"] = df["Visibility"].round(0)

#print(df["Visibility"].head())

# HANDLE MISSING VALUES
 
#print("\nHandling Missing Values...")

df["Temperature"] = df["Temperature"].fillna(df["Temperature"].median())

# HANDLE MISSING VISIBILITY
 
df.drop(columns=["Accident_Occurred"], inplace=True)
#print("\nHandling Missing Visibility...")

np.random.seed(42)

missing = df["Visibility"].isna()

generated_visibility = np.random.normal(loc=8000, scale=2500, size=missing.sum())

generated_visibility = np.clip(generated_visibility,200,16093)

df.loc[missing, "Visibility"] = generated_visibility.round(0)

print(df["Visibility"].describe())
df["Weather"] = df["Weather"].fillna("Other")

#print(df.isnull().sum())

# NORMALIZE WEATHER

print("\nNormalizing Weather...")

weather_map = {

    "Clear":"Clear",
    "Fair":"Clear",
    "Sunny":"Clear",

    "Clouds":"Cloudy",
    "Cloudy":"Cloudy",
    "Overcast":"Cloudy",

    "Rain":"Rain",
    "Light Rain":"Rain",
    "Heavy Rain":"Rain",
    "Drizzle":"Rain",

    "Snow":"Snow",
    "Light Snow":"Snow",
    "Heavy Snow":"Snow",

    "Mist":"Fog",
    "Fog":"Fog",
    "Haze":"Fog"

}

df["Weather"] = (df["Weather"].map(weather_map).fillna("Other"))
print(df["Weather"].value_counts())

# DATETIME FEATURES

#print("\nExtracting Date Features...")

df["Datetime"] = pd.to_datetime(df["Datetime"],errors="coerce")
df["Month"] = df["Datetime"].dt.month
df["Day"] = df["Datetime"].dt.day
df["Hour"] = df["Datetime"].dt.hour
df["Day_of_Week"] = df["Datetime"].dt.dayofweek
df["Is_Weekend"] = (df["Day_of_Week"] >= 5).astype(int)
df["Rush_Hour"] = (
    (
        (df["Hour"] >= 7) & (df["Hour"] <= 9)
    )
    |
    (
        (df["Hour"] >= 16) & (df["Hour"] <= 19)
    )
).astype(int)
df.drop(columns=["Datetime"],inplace=True)
#print(df.head())
 
# ENCODE CATEGORICAL FEATURES
 
#print("\nEncoding Categorical Features...")

weather_encoder = LabelEncoder()
road_encoder = LabelEncoder()
traffic_encoder = LabelEncoder()

df["Weather"] = weather_encoder.fit_transform(df["Weather"])
df["Road_Condition"] = road_encoder.fit_transform(df["Road_Condition"])
df["Traffic_Density"] = traffic_encoder.fit_transform(df["Traffic_Density"])

# Save Encoders

joblib.dump(weather_encoder,os.path.join(MODEL_DIR, "weather_encoder.pkl"))

joblib.dump(road_encoder,os.path.join(MODEL_DIR, "road_encoder.pkl"))

joblib.dump(traffic_encoder,os.path.join(MODEL_DIR, "traffic_encoder.pkl"))

# print("Encoders Saved Successfully!")

# print("\nWeather Classes:")
# print(weather_encoder.classes_)

# print("\nRoad Classes:")
# print(road_encoder.classes_)

# print("\nTraffic Classes:")
# print(traffic_encoder.classes_)

# CREATE RISK SCORE
 
# print("\nCalculating Risk Score...")

df["Risk_Score"] = 0
weather_risk = {

    0:0,   # Clear
    1:1,   # Cloudy
    2:4,   # Fog
    3:2,   # Other
    4:3,   # Rain
    5:5    # Snow

}

df["Risk_Score"] += df["Weather"].map(weather_risk)
df.loc[df["Visibility"] < 500,"Risk_Score"] += 5
df.loc[(df["Visibility"] >= 500) &(df["Visibility"] < 2000),"Risk_Score"] += 3
df.loc[(df["Visibility"] >= 2000) &(df["Visibility"] < 5000),"Risk_Score"] += 1
road_risk = {
    0:0,   # Dry
    1:4,   # Slippery
    2:3,   # Under Maintenance
    3:2    # Wet
}

df["Risk_Score"] += df["Road_Condition"].map(road_risk)
traffic_risk = {
    0:4,   # High
    1:0,   # Low
    2:2,   # Medium
    3:5    # Very High
}

df["Risk_Score"] += df["Traffic_Density"].map(
    traffic_risk
)
df.loc[df["Rush_Hour"] == 1,"Risk_Score"] += 2
df.loc[df["Is_Weekend"] == 1,"Risk_Score"] += 1
df.loc[(df["Hour"] >= 21) |(df["Hour"] <= 5),"Risk_Score"] += 2

# Extremely cold

df.loc[df["Temperature"] <= 0, "Risk_Score"] += 2

# Very hot
df.loc[df["Temperature"] >= 35, "Risk_Score"] += 1
 
# CREATE TARGET
 
#print("\nCreating Risk Level...")

df["Risk_Level"] = pd.cut(
    df["Risk_Score"],
    bins=[-1,4,8,100],
    labels=[
        "Low",
        "Medium",
        "High"
    ]
)
 
# SAVE DATASET
 
df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("Preprocessing Complete")
print(df.head())
print("\nRisk Level Distribution")
print(df["Risk_Level"].value_counts())
print("\nRisk Score Statistics")
print(df["Risk_Score"].describe())
print("\nSaved To:")
print(OUTPUT_FILE)
print(df.info())