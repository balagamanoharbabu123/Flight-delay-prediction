"""
STEP 2 - EXPLORATORY DATA ANALYSIS (EDA)
Run:  python src/02_eda.py

Creates charts in reports/figures/ - the Streamlit app shows these on the
"Data Insights" page. Each chart answers one simple question.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # lets us save charts without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.common import CLEAN_CSV, FIG_DIR, NUMERIC_FEATURES, TARGET

FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
BLUE, RED = "#2E75B6", "#D9534F"

df = pd.read_csv(CLEAN_CSV, parse_dates=["Flight_Date"])
df["Status"] = df[TARGET].map({0: "Not Delayed", 1: "Delayed"})


def save(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / name, dpi=130)
    plt.close()
    print("saved", name)


# 1. Target distribution --------------------------------------------------
plt.figure(figsize=(5, 4))
ax = sns.countplot(data=df, x="Status", order=["Not Delayed", "Delayed"], palette=[BLUE, RED], hue="Status", legend=False)
for c in ax.containers:
    ax.bar_label(c, fmt="{:,.0f}")
plt.title("How many flights are delayed?")
plt.xlabel("")
save("eda_01_target_distribution.png")

# 2. Airline analysis -----------------------------------------------------
rate = df.groupby("Airline")[TARGET].mean().sort_values() * 100
plt.figure(figsize=(7, 4))
rate.plot(kind="barh", color=BLUE)
plt.xlabel("Delay rate (%)")
plt.title("Delay rate by airline")
plt.xlim(80, 90)
save("eda_02_airline_delay_rate.png")

# 3. Departure hour -------------------------------------------------------
rate = df.groupby("Scheduled_Departure_Hour")[TARGET].mean() * 100
plt.figure(figsize=(8, 4))
plt.bar(rate.index, rate.values, color=[RED if h in (7, 8, 9, 10, 17, 18, 19, 20, 21) else BLUE for h in rate.index])
plt.xlabel("Scheduled departure hour")
plt.ylabel("Delay rate (%)")
plt.title("Delay rate by hour (red = peak hours)")
save("eda_03_departure_hour.png")

# 4. Weather --------------------------------------------------------------
rate = df.groupby("Weather")[TARGET].agg(["mean", "count"])
rate = rate[rate["count"] > 100].sort_values("mean") * [100, 1]
plt.figure(figsize=(6, 4))
plt.bar(rate.index, rate["mean"], color=BLUE)
plt.ylabel("Delay rate (%)")
plt.ylim(80, 95)
plt.title("Delay rate by weather")
save("eda_04_weather.png")

# 5. Airport congestion ---------------------------------------------------
plt.figure(figsize=(7, 4))
sns.kdeplot(data=df, x="Origin_Congestion_Index", hue="Status", fill=True, common_norm=False,
            palette={"Delayed": RED, "Not Delayed": BLUE})
plt.title("Airport congestion: delayed vs not delayed")
save("eda_05_congestion.png")

# 6. Day of week and month ------------------------------------------------
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
r = df.groupby("Day_of_Week")[TARGET].mean() * 100
axes[0].bar([days[i] for i in r.index], r.values, color=BLUE)
axes[0].set_title("Delay rate by day of week")
axes[0].set_ylim(80, 92)
r = df.groupby("Month")[TARGET].mean() * 100
axes[1].bar(r.index, r.values, color=BLUE)
axes[1].set_title("Delay rate by month")
axes[1].set_ylim(80, 92)
axes[1].set_xlabel("Month")
save("eda_06_day_month.png")

# 7. Turnaround risk + previous delay ------------------------------------
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Status", y="Turnaround_Risk_Index", order=["Not Delayed", "Delayed"],
            palette=[BLUE, RED], hue="Status", legend=False)
plt.title("Turnaround risk index vs delay status")
plt.xlabel("")
save("eda_07_turnaround_risk.png")

# 8. Correlation (Departure_Delay is left out - it is leakage) ------------
plt.figure(figsize=(10, 8))
corr = df[NUMERIC_FEATURES + [TARGET]].corr()
sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 6})
plt.title("Correlation heatmap")
save("eda_08_correlation.png")

top = corr[TARGET].drop(TARGET).sort_values(ascending=False)
print("\nTop correlations with delay:\n", top.head(5).round(3).to_string())
