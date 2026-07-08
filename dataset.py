import os
import kagglehub
import numpy as np
import pandas as pd
 
# CREATE DATA DIRECTORY

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# CACHE FILES
 
US_CACHE = os.path.join(DATA_DIR, "us_accidents.csv")
METRO_CACHE = os.path.join(DATA_DIR, "metro.csv")
SYNTHETIC_CACHE = os.path.join(DATA_DIR, "synthetic.csv")


# DOWNLOAD / LOAD DATASETS
 
def load_us():

    if os.path.exists(US_CACHE):
        print("Loading US dataset...")
        return pd.read_csv(US_CACHE)

    path = kagglehub.dataset_download("sobhanmoosavi/us-accidents")

    df = pd.read_csv(
    os.path.join(path, "US_Accidents_March23.csv"),
    usecols=[
        "Temperature(F)",
        "Weather_Condition",
        "Visibility(mi)",
        "Start_Time"
    ]
)

    # Keep only recent years if you're filtering
    df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
    df = df[df["Start_Time"].dt.year >= 2023]

    # Sample 50,000 rows
    df = df.sample(
        n=50000,
        random_state=42
    )


    df.to_csv(US_CACHE, index=False)

    return df



def load_metro():

    if os.path.exists(METRO_CACHE):
        print("Loading Metro dataset...")
        return pd.read_csv(METRO_CACHE)

    path = kagglehub.dataset_download("rgupta12/metro-interstate-traffic-volume")

    df = pd.read_csv(
        os.path.join(path,"Metro_Interstate_Traffic_Volume.csv")
    )
    df.to_csv(METRO_CACHE, index=False)
    return df

def load_synthetic():

    if os.path.exists(SYNTHETIC_CACHE):
        print("Loading Synthetic dataset...")
        return pd.read_csv(SYNTHETIC_CACHE)

    path = kagglehub.dataset_download("kundanbedmutha/transportation-and-accident-prediction-dataset")

    df = pd.read_csv(
        os.path.join(path,"Synthetic_Transportation_Dataset_Expanded_v2.csv")
    )
    df.to_csv(SYNTHETIC_CACHE, index=False)
    return df


#print("\nLoading datasets...\n")

us_df = load_us()
metro_df = load_metro()
synthetic_df = load_synthetic()

 
# KEEP REQUIRED COLUMNS
 
us_df = us_df[[
    "Temperature(F)",
    "Weather_Condition",
    "Visibility(mi)",
    "Start_Time"
]].copy()

metro_df = metro_df[[
    "temp",
    "weather_main",
    "traffic_volume",
    "date_time"
]].copy()

synthetic_df = synthetic_df[[
    "Visibility(m)",
    "Road_Condition",
    "Traffic_Density",
    "Accident_Occurred"
]].copy()

# PREPARE US DATASET
 
us_df.rename(columns={
    "Temperature(F)": "Temperature",
    "Weather_Condition": "Weather",
    "Visibility(mi)": "Visibility",
    "Start_Time": "Datetime"
}, inplace=True)

us_df["Accident_Occurred"] = 1

# PREPARE METRO DATASET

metro_df.rename(columns={
    "temp": "Temperature",
    "weather_main": "Weather",
    "date_time": "Datetime",
    "traffic_volume": "Traffic_Volume"
}, inplace=True)

metro_df["Visibility"] = np.nan
metro_df["Accident_Occurred"] = 0

# CREATE SYNTHETIC POOLS
 

synthetic_df["Accident_Occurred"] = (
    synthetic_df["Accident_Occurred"]
    .astype(str)
    .str.lower()
)

synthetic_df["Accident_Occurred"] = synthetic_df[
    "Accident_Occurred"
].map({
    "yes": 1,
    "no": 0
})

synthetic_accident = synthetic_df[
    synthetic_df["Accident_Occurred"] == 1
]

synthetic_non = synthetic_df[
    synthetic_df["Accident_Occurred"] == 0
]

# ENRICH US DATASET

sample_acc = synthetic_accident.sample(
    n=len(us_df),
    replace=True,
    random_state=42
).reset_index(drop=True)

us_df = us_df.reset_index(drop=True)

us_df["Road_Condition"] = sample_acc["Road_Condition"]
us_df["Traffic_Density"] = sample_acc["Traffic_Density"]
 
# ENRICH METRO DATASET

sample_non = synthetic_non.sample(
    n=len(metro_df),
    replace=True,
    random_state=42
).reset_index(drop=True)

metro_df = metro_df.reset_index(drop=True)

metro_df["Road_Condition"] = sample_non["Road_Condition"]
metro_df["Traffic_Density"] = sample_non["Traffic_Density"]

# COMMON COLUMNS

columns = [
    "Temperature",
    "Weather",
    "Visibility",
    "Road_Condition",
    "Traffic_Density",
    "Datetime",
    "Accident_Occurred"
]

us_df = us_df[columns]
metro_df = metro_df[columns]

# MERGE
 
final_df = pd.concat(
    [us_df, metro_df],
    ignore_index=True
)

# Shuffle

final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# SAVE
 
OUTPUT = os.path.join(
    DATA_DIR,
    "final_dataset.csv"
)

final_df.to_csv(
    OUTPUT,
    index=False
)

print("Dataset Created Successfully")
print(final_df.head())
print("\nShape :", final_df.shape)
print("\nSaved to :", OUTPUT)
print(final_df.info())