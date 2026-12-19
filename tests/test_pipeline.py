"""
Simple tests (Section 19 of the project documentation).
Run:  pytest -q
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.common import CLEAN_CSV, FEATURES, LEAKAGE_COLUMNS, MODEL_PATH, TARGET


def test_data_is_valid():
    df = pd.read_csv(CLEAN_CSV)
    assert df.shape == (150000, 23)
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert set(df[TARGET].unique()) <= {0, 1}
    assert df["Scheduled_Departure_Hour"].between(0, 23).all()


def test_no_leakage_in_features():
    assert TARGET not in FEATURES
    for col in LEAKAGE_COLUMNS:
        assert col not in FEATURES


def test_model_predicts_valid_output():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(CLEAN_CSV).head(200)
    pred = model.predict(df[FEATURES])
    proba = model.predict_proba(df[FEATURES])[:, 1]
    assert set(pred) <= {0, 1}
    assert ((proba >= 0) & (proba <= 1)).all()
