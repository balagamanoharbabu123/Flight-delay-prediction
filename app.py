"""
Flight Delay Prediction - Streamlit web app
Run:  streamlit run app.py

Pages (Section 16 of the project documentation):
  Home | Predict Delay | Model Performance | Data Insights | About Project
"""
import json
from datetime import date

import joblib
import pandas as pd
import streamlit as st

from src.common import FEATURES, FIG_DIR, METRICS_PATH, MODEL_PATH, PEAK_HOURS

st.set_page_config(page_title="Flight Delay Prediction", page_icon="✈️", layout="wide")

# ---------------------------------------------------------------------------
# Load the saved model and metrics ONCE (cache = fast app)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python src/03_train_model.py` first.")
    st.stop()

metrics = load_metrics()
model = load_model(MODEL_PATH)          # the best model (used for airport list, home page)
MODEL_FILES = metrics.get("model_files", {})

AIRLINES = ["IndiGo", "Air India", "Air India Express", "Akasa Air", "SpiceJet",
            "Vistara", "Star Air", "Alliance Air", "Fly91"]
AIRPORTS = sorted(model.named_steps["prep"].named_transformers_["cat"].categories_[1])
WEATHER = ["Clear/Partly Cloudy", "Cloudy", "Rain", "Heavy Rain"]

# Friendly names for well-known airport codes (others are shown as the plain code)
CITY = {"DEL": "Delhi", "BOM": "Mumbai", "BLR": "Bengaluru", "HYD": "Hyderabad", "MAA": "Chennai",
        "CCU": "Kolkata", "COK": "Kochi", "GOI": "Goa", "AMD": "Ahmedabad", "PNQ": "Pune",
        "JAI": "Jaipur", "LKO": "Lucknow", "GAU": "Guwahati", "TRV": "Thiruvananthapuram",
        "PAT": "Patna", "BBI": "Bhubaneswar", "IXC": "Chandigarh", "SXR": "Srinagar",
        "VNS": "Varanasi", "IDR": "Indore", "NAG": "Nagpur", "ATQ": "Amritsar", "BHO": "Bhopal",
        "RPR": "Raipur", "VTZ": "Visakhapatnam", "VGA": "Vijayawada", "CJB": "Coimbatore",
        "UDR": "Udaipur", "JDH": "Jodhpur", "IXJ": "Jammu", "IXR": "Ranchi", "TIR": "Tirupati"}


def airport_label(code):
    return f"{code} - {CITY[code]}" if code in CITY else code


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("✈️ Flight Delay")
page = st.sidebar.radio("Go to", ["Home", "Predict Delay", "Model Performance",
                                  "Data Insights", "About Project"])
st.sidebar.markdown("---")
_names = list(MODEL_FILES) or [metrics["best_model"]]
chosen = st.sidebar.selectbox(
    "Prediction model", _names, key="model_choice",
    index=_names.index(metrics["best_model"]) if metrics["best_model"] in _names else 0,
    help="Choose the option from the list (do not just type). Then click Predict again.")
active_model = load_model(MODEL_PATH.parent / MODEL_FILES[chosen]) if MODEL_FILES else model
if not MODEL_FILES:
    st.sidebar.warning("Only one model is available. Replace src/03_train_model.py with the new version "
                       "and run `python src/03_train_model.py` to unlock Random Forest and Logistic Regression.")
st.sidebar.caption("Built with Python, scikit-learn and Streamlit.")


# ===========================================================================
# HOME
# ===========================================================================
if page == "Home":
    st.title("✈️ Flight Delay Prediction using Machine Learning")
    st.write("This app predicts whether an Indian domestic flight is **likely to be delayed**, "
             "using flight details, departure time, weather and airport conditions.")

    best = metrics["best_model"]
    r = metrics["results"][best]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records used", f"{metrics['train_rows'] + metrics['test_rows']:,}")
    c2.metric("Best model", best)
    c3.metric("Accuracy (test)", f"{r['accuracy']:.1%}")
    c4.metric("Recall - delayed flights", f"{r['recall']:.1%}")

    st.subheader("How to use")
    st.markdown("""
1. Open **Predict Delay** in the left menu.
2. Enter the flight details and weather.
3. Click **Predict** to see *Likely to be Delayed* or *Likely to be On Time*, with a probability.
4. See **Model Performance** and **Data Insights** to understand how the model works.
""")
    st.info("A flight is called **delayed** when it leaves the gate late (the dataset marks delays of 19+ minutes). "
            "The app predicts *delayed or not* - it does not predict the exact minutes.")


# ===========================================================================
# PREDICT
# ===========================================================================
elif page == "Predict Delay":
    st.title("🔮 Predict Flight Delay")

    st.info(f"Active model: **{chosen}** (change it in the left sidebar, then click Predict again)")
    st.caption("A Decision Tree gives 'step-like' probabilities: many different inputs land in the same "
               "group and show the same percentage. Random Forest averages 100 trees, so its probability "
               "changes more smoothly.")

    with st.form("prediction_form"):
        st.subheader("1. Flight details")
        c1, c2, c3 = st.columns(3)
        airline = c1.selectbox("Airline", AIRLINES)
        origin = c2.selectbox("Origin airport", AIRPORTS, index=AIRPORTS.index("DEL"), format_func=airport_label)
        destination = c3.selectbox("Destination airport", AIRPORTS, index=AIRPORTS.index("BOM"), format_func=airport_label)

        c1, c2, c3, c4 = st.columns(4)
        flight_number = c1.text_input("Flight number (optional)", placeholder="e.g. 6E 204")
        flight_date = c2.date_input("Flight date", value=date.today())
        dep_hour = c3.number_input("Departure hour (0-23)", 0, 23, 9)
        dep_min = c4.number_input("Departure minute (0-59)", 0, 59, 30)

        st.subheader("2. Weather")
        c1, c2, c3 = st.columns(3)
        weather = c1.selectbox("Weather condition", WEATHER)
        temp = c2.slider("Temperature (°C)", 10.0, 45.0, 27.0, 0.5)
        humidity = c3.slider("Humidity (%)", 20.0, 100.0, 56.0, 1.0)
        c1, c2, c3 = st.columns(3)
        wind = c1.slider("Wind speed (km/h)", 0.0, 35.0, 6.0, 0.5)
        visibility = c2.slider("Visibility (km)", 5.0, 15.0, 11.0, 0.1)
        rain = c3.slider("Rainfall (mm)", 0.0, 30.0, 0.5, 0.1)
        cloud = st.slider("Cloud cover (%)", 0.0, 90.0, 25.0, 1.0)

        st.subheader("3. Airport and operations")
        c1, c2, c3 = st.columns(3)
        congestion = c1.slider("Origin congestion index (0-100)", 0.0, 100.0, 70.0, 1.0,
                               help="How busy the origin airport is. Higher = busier.")
        prev_delay = c2.slider("Previous flight delay (minutes)", 0, 75, 5,
                               help="Delay of the earlier flight that used the same aircraft.")
        turnaround = c3.slider("Turnaround risk index", 0.0, 90.0, 35.0, 0.5,
                               help="Risk that the aircraft turnaround between flights is too tight.")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        if origin == destination:
            st.error("Origin and destination airports must be different.")
            st.stop()

        # Values we can work out from the date and hour (same rules as the dataset)
        day_of_week = flight_date.weekday()          # Monday = 0
        row = {
            "Airline": airline, "Origin_Airport": origin, "Destination_Airport": destination,
            "Weather": weather,
            "Scheduled_Departure_Hour": dep_hour, "Scheduled_Departure_Minute": dep_min,
            "Day_of_Week": day_of_week, "Month": flight_date.month,
            "Is_Weekend": int(day_of_week >= 5), "Peak_Hour": int(dep_hour in PEAK_HOURS),
            "Temperature_C": temp, "Humidity_pct": humidity, "Wind_Speed_kmh": wind,
            "Visibility_km": visibility, "Rainfall_mm": rain, "Cloud_Cover_pct": cloud,
            "Origin_Congestion_Index": congestion, "Previous_Flight_Delay_Minutes": prev_delay,
            "Turnaround_Risk_Index": turnaround,
        }
        X_new = pd.DataFrame([row])[FEATURES]       # same column order as training

        pred = int(active_model.predict(X_new)[0])
        prob = float(active_model.predict_proba(X_new)[0][1])

        st.markdown("---")
        st.subheader("Result")
        label = f" ({flight_number})" if flight_number.strip() else ""
        if pred == 1:
            st.error(f"⚠️ {airline}{label} {origin} → {destination}: **Likely to be Delayed**")
        else:
            st.success(f"✅ {airline}{label} {origin} → {destination}: **Likely to be On Time**")

        st.write(f"Estimated probability of delay: **{prob:.1%}**  (model: {chosen})")
        st.progress(prob)

        # Simple, rule-based hints from the EDA patterns (not an exact model explanation)
        hints = []
        if congestion >= 75:
            hints.append("The origin airport is **very congested** (index ≥ 75).")
        if turnaround >= 40:
            hints.append("The **turnaround risk** is high (index ≥ 40).")
        if row["Peak_Hour"]:
            hints.append("Departure is in a **peak hour** (07-10 or 17-21).")
        if prev_delay >= 10:
            hints.append("The **previous flight was already late**.")
        if weather in ("Rain", "Heavy Rain"):
            hints.append(f"Weather is **{weather.lower()}**.")
        if hints:
            st.markdown("**Factors that usually raise delay risk in this data:**")
            for h in hints:
                st.markdown(f"- {h}")

        st.caption("This is a model estimate based on past data, not an official airline forecast.")
        with st.expander("Show the exact input sent to the model"):
            st.dataframe(X_new.T.astype(str).rename(columns={0: "value"}))


# ===========================================================================
# MODEL PERFORMANCE
# ===========================================================================
elif page == "Model Performance":
    st.title("📊 Model Performance")
    best = metrics["best_model"]
    st.success(f"Selected model: **{best}**  (trained on {metrics['train_rows']:,} flights, "
               f"tested on {metrics['test_rows']:,} unseen flights)")

    table = pd.DataFrame({k: {m: v[m] for m in ["accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc"]}
                          for k, v in metrics["results"].items()}).T
    table.columns = ["Accuracy", "Precision", "Recall", "F1 (Delayed)", "Macro F1", "ROC-AUC"]
    st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8cf"), width="stretch")

    st.markdown(f"""
**How to read this table**
- **Accuracy** - percentage of all predictions that are correct.
- **Precision** - of the flights predicted *Delayed*, how many really were delayed.
- **Recall** - of the flights that really were delayed, how many the model caught.
- **Macro F1** - F1 score averaged over *both* classes. Because only about {metrics['delayed_share']:.0%} of flights
  are delayed, a model that always says "Delayed" gets a high F1 (see Baseline) but a very low Macro F1.
  That is why we choose the model by **Macro F1**.
""")

    c1, c2 = st.columns(2)
    c1.image(str(FIG_DIR / "model_02_confusion_matrix.png"), caption="Confusion matrix (best model)")
    c2.image(str(FIG_DIR / "model_01_comparison.png"), caption="Model comparison")
    c1, c2 = st.columns(2)
    c1.image(str(FIG_DIR / "model_03_roc_curve.png"), caption="ROC curves")
    c2.image(str(FIG_DIR / "model_04_feature_importance.png"), caption="Most important features")

    cm = metrics["results"][best]["confusion_matrix"]
    st.markdown(f"""
**Confusion matrix in simple words ({best})**
- Correctly predicted delayed flights: **{cm['tp']:,}**
- Correctly predicted on-time flights: **{cm['tn']:,}**
- Delayed flights predicted as on-time (missed delays): **{cm['fn']:,}**
- On-time flights predicted as delayed (false alarms): **{cm['fp']:,}**
""")
    st.warning("Important: the column **Departure_Delay** was removed before training. The target "
               "(Delayed / Not Delayed) is calculated from it, and it is only known after the flight leaves. "
               "Keeping it would give unrealistic ~100% accuracy (data leakage).")


# ===========================================================================
# DATA INSIGHTS
# ===========================================================================
elif page == "Data Insights":
    st.title("🔎 Data Insights (EDA)")
    charts = [
        ("eda_01_target_distribution.png", "Most flights in this dataset are delayed, so the data is imbalanced."),
        ("eda_05_congestion.png", "Delayed flights depart from more congested airports - the strongest pattern."),
        ("eda_07_turnaround_risk.png", "A higher turnaround risk index goes with more delays."),
        ("eda_03_departure_hour.png", "Peak hours (red) have a clearly higher delay rate than off-peak hours."),
        ("eda_04_weather.png", "Rain and heavy rain increase the delay rate a little."),
        ("eda_02_airline_delay_rate.png", "Airlines are very similar - airline alone does not explain delays."),
        ("eda_06_day_month.png", "Weekends (Sat, Sun) have a clearly higher delay rate (about 91% vs 85%); months look similar."),
        ("eda_08_correlation.png", "Correlation of each numeric feature with the delay target."),
    ]
    for i in range(0, len(charts), 2):
        cols = st.columns(2)
        for col, (fname, caption) in zip(cols, charts[i:i + 2]):
            col.image(str(FIG_DIR / fname), caption=caption)


# ===========================================================================
# ABOUT
# ===========================================================================
else:
    st.title("ℹ️ About this Project")
    st.markdown("""
**Problem:** Passengers and airlines do not always know in advance if a flight will be delayed.
**Goal:** Build a classification model that predicts *Delayed* or *Not Delayed*.

**Dataset:** `india_flight_delay_model` - 150,000 flights (2023-2025), 23 columns, no missing values or duplicates.

**Workflow**

`Dataset → Cleaning → Validation → EDA → Feature Preparation → Model Training → Evaluation → Streamlit App`

**Algorithms:** Logistic Regression, Decision Tree, Random Forest (plus a baseline for comparison).

**Technology:** Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib, Streamlit.

**Limitations and future work**
- The dataset is likely synthetic/simulated, so real-world accuracy may be different.
- Real-time weather and live airport data could be added.
- Delay duration (minutes) could be a separate regression project.
""")