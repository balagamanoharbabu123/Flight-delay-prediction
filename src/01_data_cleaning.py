"""
STEP 1 - DATA CLEANING AND VALIDATION
Run:  python src/01_data_cleaning.py

What this script does (same as Section 10 of the project documentation):
  1. Load the dataset
  2. Check structure (rows, columns, data types)
  3. Check missing values
  4. Check duplicate records
  5. Convert Flight_Date to a real date
  6. Validate important columns (hour, minute, target, ranges)
  7. Check outliers (we only REPORT them - we do not delete them)
  8. Save the cleaned dataset + a validation report
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.common import CLEAN_CSV, RAW_CSV, REPORT_DIR, TARGET

lines = []  # we collect every message so we can also save it as a report


def log(text=""):
    print(text)
    lines.append(str(text))


# 1. Load ------------------------------------------------------------------
df = pd.read_csv(RAW_CSV)
log("=== 1. DATASET LOADED ===")
log(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")

# 2. Structure -------------------------------------------------------------
log("\n=== 2. COLUMNS AND DATA TYPES ===")
log(df.dtypes.to_string())

# 3. Missing values --------------------------------------------------------
missing = int(df.isna().sum().sum())
log(f"\n=== 3. MISSING VALUES === \nTotal missing values: {missing}")

# 4. Duplicates ------------------------------------------------------------
dups = int(df.duplicated().sum())
log(f"\n=== 4. DUPLICATE ROWS ===\nDuplicate rows: {dups}")
if dups:
    df = df.drop_duplicates()
    log("Duplicates removed.")

# Clean text columns (remove accidental spaces)
for col in ["Airline", "Flight_Number", "Origin_Airport", "Destination_Airport", "Weather"]:
    df[col] = df[col].astype(str).str.strip()

# 5. Date conversion -------------------------------------------------------
df["Flight_Date"] = pd.to_datetime(df["Flight_Date"], errors="coerce")
bad_dates = int(df["Flight_Date"].isna().sum())
log(f"\n=== 5. DATE CHECK ===\nInvalid dates: {bad_dates}")
log(f"Date range: {df['Flight_Date'].min().date()}  ->  {df['Flight_Date'].max().date()}")
df = df.dropna(subset=["Flight_Date"])

# 6. Validation ------------------------------------------------------------
log("\n=== 6. VALIDATION CHECKS ===")
checks = {
    "Invalid target values (not 0/1)": (~df[TARGET].isin([0, 1])).sum(),
    "Invalid departure hour (not 0-23)": (~df["Scheduled_Departure_Hour"].between(0, 23)).sum(),
    "Invalid departure minute (not 0-59)": (~df["Scheduled_Departure_Minute"].between(0, 59)).sum(),
    "Humidity outside 0-100": (~df["Humidity_pct"].between(0, 100)).sum(),
    "Cloud cover outside 0-100": (~df["Cloud_Cover_pct"].between(0, 100)).sum(),
    "Negative rainfall": (df["Rainfall_mm"] < 0).sum(),
    "Origin == Destination": (df["Origin_Airport"] == df["Destination_Airport"]).sum(),
    "Day_of_Week does not match date": (df["Flight_Date"].dt.dayofweek != df["Day_of_Week"]).sum(),
    "Month does not match date": (df["Flight_Date"].dt.month != df["Month"]).sum(),
}
for name, count in checks.items():
    log(f"{'OK  ' if count == 0 else 'WARN'} {name}: {int(count)}")

# Extra observations a reviewer may ask about
log("\n--- Extra observations ---")
log(f"Class balance ->\n{df[TARGET].value_counts(normalize=True).round(3).to_string()}")
icao = sorted(a for a in df["Origin_Airport"].unique() if len(a) == 4)
log(f"Airport codes with 4 letters (ICAO style, others are 3-letter IATA): {icao}")
log(f"Weather categories:\n{df['Weather'].value_counts().to_string()}")

# 7. Outliers (IQR rule) - reported only ----------------------------------
log("\n=== 7. OUTLIER CHECK (IQR rule, reported not removed) ===")
for col in ["Temperature_C", "Humidity_pct", "Wind_Speed_kmh", "Visibility_km",
            "Rainfall_mm", "Cloud_Cover_pct", "Origin_Congestion_Index",
            "Previous_Flight_Delay_Minutes", "Turnaround_Risk_Index"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    log(f"{col:32s} outliers: {n_out:6,} ({n_out / len(df):.2%})")
log("Outliers look like real extreme weather / busy days, so we keep them.")

# 8. Save -----------------------------------------------------------------
CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(CLEAN_CSV, index=False)
log(f"\n=== 8. SAVED === \nCleaned file: {CLEAN_CSV}  ({len(df):,} rows)")

REPORT_DIR.mkdir(exist_ok=True)
(REPORT_DIR / "validation_report.txt").write_text("\n".join(lines), encoding="utf-8")
