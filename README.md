# ✈️ Flight Delay Prediction using Machine Learning

An end-to-end Data Science project: clean a 150,000-row Indian domestic flight dataset, explore it,
train classification models, and serve predictions through a **Streamlit** web app.

**Question answered:** *Given the flight, weather and airport conditions, will this flight be delayed?*

## Results (20% unseen test data = 30,000 flights)

| Model | Accuracy | Precision | Recall | F1 (Delayed) | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Baseline (always "Delayed") | 0.866 | 0.866 | 1.000 | 0.928 | 0.464 | 0.500 |
| Logistic Regression | 0.816 | 0.959 | 0.822 | 0.885 | 0.707 | 0.854 |
| **Decision Tree (selected)** | **0.932** | 0.958 | 0.963 | **0.961** | **0.851** | 0.856 |
| Random Forest | 0.915 | 0.959 | 0.943 | 0.951 | 0.825 | 0.856 |

**Why Macro F1 to choose the model?** 86.6% of flights are delayed, so a "dumb" model that always says
*Delayed* already scores 86.6% accuracy. Macro F1 gives equal weight to both classes, so it exposes that.

**Important:** the column `Departure_Delay` is **removed** before training. The target is calculated from it
and it is only known after the flight departs (**data leakage**). Using it would give ~100% accuracy that
means nothing in real life.

## Project structure

```
flight-delay-prediction/
├── app.py                     # Streamlit web app (5 pages)
├── requirements.txt
├── data/
│   ├── raw/                   # original CSV
│   └── processed/             # cleaned CSV (created by step 1)
├── src/
│   ├── common.py              # shared column names and paths
│   ├── 01_data_cleaning.py    # cleaning + validation
│   ├── 02_eda.py              # charts
│   └── 03_train_model.py      # train, compare, save model
├── models/                    # best_model.joblib, metrics.json, model_comparison.csv
├── reports/                   # validation_report.txt + figures/
├── tests/test_pipeline.py     # pytest checks
└── PROJECT_GUIDE.md           # simple explanation + review/interview questions
```

## How to run

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows      |   source .venv/bin/activate   (Mac/Linux)

# 2. install libraries
pip install -r requirements.txt

# 3. run the pipeline (the repo already contains the outputs, so this is optional)
python src/01_data_cleaning.py
python src/02_eda.py
python src/03_train_model.py

# 4. test and start the app
pytest -q
streamlit run app.py
```

The app opens at http://localhost:8501.
## Screenshots
<img width="960" height="439" alt="Screenshot 2026-12-19 105628" src="https://github.com/user-attachments/assets/8403a598-1011-42e9-9386-94062e62ac77" />
<img width="960" height="438" alt="Screenshot 2026-12-19 105702" src="https://github.com/user-attachments/assets/0afc06e1-617d-42b1-bfc2-a2f4a6ea9813" />
<img width="960" height="445" alt="Screenshot 2026-12-19 105715" src="https://github.com/user-attachments/assets/c38dafb1-3181-40fc-93ef-11c1b5ca9d79" />
<img width="960" height="438" alt="Screenshot 2026-12-19 105740" src="https://github.com/user-attachments/assets/784ed0ee-1001-441f-a8e0-071829724a01" />
<img width="960" height="445" alt="Screenshot 2026-12-19 105808" src="https://github.com/user-attachments/assets/65e3cc9e-2cf0-4ede-8651-a0ce52ee31ce" />
<img width="1920" height="888" alt="image" src="https://github.com/user-attachments/assets/630657a8-b1b1-4090-9553-16ab9b46d741" />






## App pages
- **Home** – summary and key numbers
- **Predict Delay** – enter flight + weather + airport details → *Likely to be Delayed / On Time* + probability
- **Model Performance** – metrics table, confusion matrix, ROC curve, feature importance
- **Data Insights** – EDA charts with plain-English captions
- **About Project** – problem, workflow, limitations

## Key findings from EDA
- Origin airport congestion and turnaround risk are the strongest signals of delay.
- Peak hours (07–10 and 17–21) and weekends have higher delay rates.
- Rain increases delay rate slightly; airlines look very similar to each other.

## Limitations / future work
- One train/test split is used; cross-validation would make the numbers more robust.
- The data looks very clean and regular, so it may be simulated; real data could behave differently.
- Add real-time weather/airport data; predict delay minutes as a separate regression task.

## Tech stack
Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Joblib · Streamlit
