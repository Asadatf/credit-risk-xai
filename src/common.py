"""Shared constants and helpers used by the training scripts and the app."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit_default.csv"
ART = ROOT / "artifacts"
RES = ROOT / "results"
SEED = 42
TARGET = "default"

PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
CAT = ["SEX", "EDUCATION", "MARRIAGE"]
RAW_FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY + BILL + PAMT

LABELS = {
    "LIMIT_BAL": "Credit limit (NT$)",
    "SEX": "Sex",
    "EDUCATION": "Education",
    "MARRIAGE": "Marital status",
    "AGE": "Age",
    **{f"PAY_{i}": f"Repayment status, {m}" for i, m in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"])},
    **{f"BILL_AMT{i}": f"Bill amount, {m}" for i, m in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"])},
    **{f"PAY_AMT{i}": f"Amount paid, {m}" for i, m in zip(range(1, 7), ["Sep", "Aug", "Jul", "Jun", "May", "Apr"])},
}
CODES = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
PAY_CODES = {-2: "No credit used", -1: "Paid in full", 0: "Revolving (min. paid)",
             **{k: f"{k} month{'s' if k > 1 else ''} late" for k in range(1, 10)}}


def load():
    df = pd.read_csv(DATA)
    return df[RAW_FEATURES], df[TARGET]


def slog(x):
    """Signed log: keeps the sign of negative bill amounts, squashes the long right tail."""
    return np.sign(x) * np.log1p(np.abs(x))


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise engineered features (no statistics learned -> no leakage)."""
    X = X.copy()
    X["UTIL_1"] = X["BILL_AMT1"] / X["LIMIT_BAL"]
    X["AVG_UTIL"] = X[BILL].mean(axis=1) / X["LIMIT_BAL"]
    X["PAY_RATIO_1"] = X["PAY_AMT1"] / X["BILL_AMT1"].clip(lower=1)
    X["MONTHS_LATE"] = (X[PAY] > 0).sum(axis=1)
    X["MAX_DELAY"] = X[PAY].max(axis=1)
    X["TOTAL_PAID_6M"] = X[PAMT].sum(axis=1)
    X["BILL_TREND"] = X["BILL_AMT1"] - X["BILL_AMT6"]
    return X
