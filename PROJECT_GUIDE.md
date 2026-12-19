# Project Guide (read this before your review)

## 1. The project in one minute
"I built a machine learning model that predicts whether an Indian domestic flight will be delayed.
I cleaned and validated 150,000 flight records, explored the data, trained three classification models,
chose the best one, and deployed it as a Streamlit web app where a user enters flight and weather details
and gets a prediction with a probability."

## 2. What each file does
| File | What it does | Plain-English idea |
|---|---|---|
| `src/01_data_cleaning.py` | loads CSV, checks missing/duplicates/dates/ranges, saves clean CSV | "Is my data trustworthy?" |
| `src/02_eda.py` | draws charts | "What patterns exist?" |
| `src/03_train_model.py` | splits data, trains models, compares, saves best | "Teach the computer and test it" |
| `app.py` | the website | "Let a user try the model" |
| `src/common.py` | column lists and paths | one place for settings |

## 3. Key concepts in simple words
- **Classification:** predicting a category (Delayed / Not Delayed), not a number.
- **Train/test split (80/20):** the model learns on 80% and is exam-tested on 20% it has never seen.
- **Stratified split:** both parts keep the same 87% / 13% mix of delayed / on-time.
- **One-Hot Encoding:** turns text such as "IndiGo" into 0/1 columns, because models need numbers.
- **Scaling (StandardScaler):** puts numbers (like temperature and humidity) on a similar scale.
- **Pipeline:** bundles preprocessing + model, so the app applies exactly the same steps as training.
- **Imbalanced data:** 87% delayed vs 13% on-time. Accuracy alone is misleading; use Macro F1, Recall, Precision.
- **class_weight="balanced":** tells the model the rare class matters equally.
- **Data leakage:** using information that would not be available at prediction time (`Departure_Delay`).
- **Joblib:** saves the trained model as a file so the app loads it instantly.

## 4. The three models
- **Logistic Regression:** calculates a probability with a weighted formula. Simple, fast, good baseline.
- **Decision Tree:** asks a chain of yes/no questions (e.g. "congestion > 70?"). Easy to explain. *Selected.*
- **Random Forest:** many trees voting together. Usually stronger, but here it was slightly lower than the single tree.

## 5. Likely review / interview questions
**Why did you remove `Departure_Delay`?**
The target is created from it (delayed flights are 19+ minutes, on-time flights are 0). It is only known after
departure, so it would leak the answer. Without it accuracy is 93%, which is realistic.

**Your accuracy is 93%, but 87% of flights are delayed. Is that good?**
A model that always says "Delayed" gets 86.6%. So I also check Macro F1 (0.85 vs 0.46 for the baseline),
Recall and ROC-AUC. The tree improves clearly over the baseline.

**Why Decision Tree and not Random Forest?**
Highest Macro F1 and accuracy on the test set, and it is easier to explain. ROC-AUC is almost identical for both.

**What do the confusion matrix numbers mean?**
Of 30,000 test flights: 25,036 delayed flights were caught, 2,918 on-time flights were correctly identified,
949 delays were missed, and 1,097 were false alarms.

**Which features matter most?**
Origin congestion index, turnaround risk index, peak hour, origin airport, previous flight delay.

**Why did you not use Flight_Number?**
It is an ID with about 50,000 unique values; it does not generalise to new flights.

**What are the limitations?**
Single train/test split (no cross-validation), data may be simulated, no live weather, only delay yes/no.

**What would you improve?**
Cross-validation and hyperparameter tuning, time-based split, live weather API, SHAP explanations,
a regression model for delay minutes.

## 6. Pushing to GitHub (first time)
```bash
cd flight-delay-prediction
git init
git add .
git commit -m "Flight delay prediction: data cleaning, EDA, model training, Streamlit app"
git branch -M main
# create an empty repo on github.com first (no README), then:
git remote add origin https://github.com/<your-username>/flight-delay-prediction.git
git push -u origin main
```
Optional free deployment: go to https://share.streamlit.io → New app → choose your repo → main file `app.py`.
