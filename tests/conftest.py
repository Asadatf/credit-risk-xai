"""Make src/ importable as top-level modules (common, xai, ...), exactly as app.py and the scripts do.
This is also required to unpickle artifacts/explainers.joblib, which references the `xai` module."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def meta() -> dict:
    return json.loads((ROOT / "artifacts" / "model_meta.json").read_text())


@pytest.fixture(scope="session")
def test_split() -> pd.DataFrame:
    return pd.read_csv(ROOT / "artifacts" / "test_split.csv")


@pytest.fixture()
def low_risk_client() -> dict:
    """The app's 'Low' preset."""
    from common import BILL, PAMT, PAY
    return {"LIMIT_BAL": 360000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 41,
            **{p: -1 for p in PAY}, **dict(zip(BILL, [12450, 9870, 15320, 8840, 11200, 7600])),
            **dict(zip(PAMT, [9870, 15320, 8840, 11200, 7600, 12000]))}
