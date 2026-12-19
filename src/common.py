"""
common.py
---------
Shared settings used by every script and by the Streamlit app.
Keeping them in ONE place means the training code and the web app
always use exactly the same column names.
"""
from pathlib import Path

# ---------- Folders ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "india_flight_delay_model_input.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "flight_delay_clean.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"

# ---------- Columns ----------
TARGET = "Delay_Target"          # 1 = Delayed, 0 = Not Delayed

# DATA LEAKAGE: Delay_Target is created FROM Departure_Delay (delayed flights
# always have a delay of 19+ minutes, on-time flights always have 0).
# Departure_Delay is only known AFTER the flight leaves, so we must NOT use it
# to predict the delay. Flight_Number is just an ID (50,000+ unique values).
LEAKAGE_COLUMNS = ["Departure_Delay"]
ID_COLUMNS = ["Flight_Number"]

CATEGORICAL_FEATURES = [
    "Airline",
    "Origin_Airport",
    "Destination_Airport",
    "Weather",
]

NUMERIC_FEATURES = [
    "Scheduled_Departure_Hour",
    "Scheduled_Departure_Minute",
    "Day_of_Week",
    "Month",
    "Is_Weekend",
    "Peak_Hour",
    "Temperature_C",
    "Humidity_pct",
    "Wind_Speed_kmh",
    "Visibility_km",
    "Rainfall_mm",
    "Cloud_Cover_pct",
    "Origin_Congestion_Index",
    "Previous_Flight_Delay_Minutes",
    "Turnaround_Risk_Index",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# In this dataset, Peak_Hour = 1 for departures between 07:00-10:59 and 17:00-21:59
PEAK_HOURS = list(range(7, 11)) + list(range(17, 22))

RANDOM_STATE = 42
