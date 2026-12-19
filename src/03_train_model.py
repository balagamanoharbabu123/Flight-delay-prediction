"""
STEP 3 - FEATURE PREPARATION, MODEL TRAINING, EVALUATION
Run:  python src/03_train_model.py

Steps (same as Section 14 of the project documentation):
  1. Load cleaned data
  2. Select input features (X) and target (y)       <- Departure_Delay is DROPPED (leakage)
  3. Split 80% train / 20% test (stratified)
  4. Preprocess: One-Hot Encode text columns, Scale numbers
  5. Train: Baseline, Logistic Regression, Decision Tree, Random Forest
  6. Evaluate: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
  7. Pick the best model and save it with joblib
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.common import (CATEGORICAL_FEATURES, CLEAN_CSV, FEATURES, FIG_DIR, METRICS_PATH,
                        MODEL_PATH, NUMERIC_FEATURES, RANDOM_STATE, TARGET)

FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# 1-2. Load data, choose X and y -----------------------------------------
df = pd.read_csv(CLEAN_CSV)
X = df[FEATURES]            # only the allowed input columns
y = df[TARGET]
print(f"Rows: {len(df):,} | Features used: {len(FEATURES)}")
print("Class distribution:\n", y.value_counts(normalize=True).round(3).to_string())

# 3. Train / test split (stratified keeps the same 87/13 ratio in both parts)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

# 4. Preprocessing --------------------------------------------------------
# Text columns -> 0/1 columns (One-Hot). Number columns -> same scale.
# handle_unknown="ignore" stops the app from crashing on an unseen category.
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ("num", StandardScaler(), NUMERIC_FEATURES),
])

# 5. Models -----------------------------------------------------------------
# class_weight="balanced" tells the model that the rare "Not Delayed" class
# is just as important as the common "Delayed" class.
models = {
    "Baseline (always Delayed)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                            class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20,
                                            class_weight="balanced", n_jobs=-1,
                                            random_state=RANDOM_STATE),
}

results, fitted, probabilities = {}, {}, {}
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    results[name] = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    fitted[name], probabilities[name] = pipe, proba
    r = results[name]
    print(f"{name:28s} acc={r['accuracy']:.3f} prec={r['precision']:.3f} rec={r['recall']:.3f} "
          f"f1={r['f1']:.3f} macroF1={r['f1_macro']:.3f} auc={r['roc_auc']:.3f}")

# 6-7. Pick the best model --------------------------------------------------
# The baseline gets a great F1 (~0.93) just by saying "Delayed" every time, so F1 alone
# is misleading here. Macro-F1 gives equal weight to BOTH classes (Delayed and Not Delayed),
# so we choose the best model by macro-F1 (ROC-AUC is shown as a second opinion).
candidates = {k: v for k, v in results.items() if not k.startswith("Baseline")}
best_name = max(candidates, key=lambda k: candidates[k]["f1_macro"])
print(f"\nBest model: {best_name}")

joblib.dump(fitted[best_name], MODEL_PATH, compress=3)
print(f"Saved model -> {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

# Also save every model, so the app can let the user switch between them
model_files = {}
for name in candidates:
    file_name = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(fitted[name], MODEL_PATH.parent / file_name, compress=3)
    model_files[name] = file_name
print("Saved models:", list(model_files.values()))

# Feature importance (Random Forest) - combine one-hot columns back to original names
fitted_model = fitted["Random Forest"]
names = fitted_model.named_steps["prep"].get_feature_names_out()
imp = fitted_model.named_steps["model"].feature_importances_
groups = {}
for n, v in zip(names, imp):
    kind, rest = n.split("__", 1)
    original = next((c for c in CATEGORICAL_FEATURES if rest.startswith(c)), rest) if kind == "cat" else rest
    groups[original] = groups.get(original, 0) + float(v)
importance = dict(sorted(groups.items(), key=lambda kv: kv[1], reverse=True))

metrics = {
    "best_model": best_name,
    "model_files": model_files,
    "test_rows": int(len(y_test)),
    "train_rows": int(len(y_train)),
    "delayed_share": float(y.mean()),
    "results": results,
    "feature_importance": importance,
    "dropped_for_leakage": ["Departure_Delay"],
}
METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
pd.DataFrame(results).T.drop(columns="confusion_matrix").round(4).to_csv(METRICS_PATH.parent / "model_comparison.csv")

# Charts ---------------------------------------------------------------------
# a) Model comparison
plot_df = pd.DataFrame(results).T[["accuracy", "recall", "f1_macro", "roc_auc"]]
plot_df.plot(kind="bar", figsize=(10, 5), rot=15)
plt.title("Model comparison on the test set")
plt.ylim(0, 1.05)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "model_01_comparison.png", dpi=130)
plt.close()

# b) Confusion matrix of the best model
cm = confusion_matrix(y_test, fitted[best_name].predict(X_test))
ConfusionMatrixDisplay(cm, display_labels=["Not Delayed", "Delayed"]).plot(cmap="Blues", values_format=",d")
plt.title(f"Confusion matrix - {best_name}")
plt.tight_layout()
plt.savefig(FIG_DIR / "model_02_confusion_matrix.png", dpi=130)
plt.close()

# c) ROC curves
plt.figure(figsize=(6, 5))
for name, proba in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc']:.2f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curves")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(FIG_DIR / "model_03_roc_curve.png", dpi=130)
plt.close()

# d) Feature importance
top = list(importance.items())[:10][::-1]
plt.figure(figsize=(7, 5))
plt.barh([k for k, _ in top], [v for _, v in top], color="#2E75B6")
plt.title("Top 10 important features (Random Forest)")
plt.tight_layout()
plt.savefig(FIG_DIR / "model_04_feature_importance.png", dpi=130)
plt.close()
print("Charts saved in reports/figures/")