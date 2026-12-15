"""Shared constants and row-wise feature helpers in src/common.py."""
import numpy as np
import pandas as pd

from common import BILL, CODES, LABELS, PAMT, PAY, PAY_CODES, RAW_FEATURES, engineer, slog


def test_feature_list_matches_dataset_schema():
    assert len(RAW_FEATURES) == 23
    assert len(set(RAW_FEATURES)) == 23
    assert set(PAY + BILL + PAMT) <= set(RAW_FEATURES)


def test_every_feature_has_a_label():
    assert set(RAW_FEATURES) <= set(LABELS)


def test_code_tables_cover_app_choices():
    assert set(PAY_CODES) == set(range(-2, 10))
    assert set(CODES) == {"SEX", "EDUCATION", "MARRIAGE"}


def test_slog_keeps_sign_and_is_monotonic():
    x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    y = slog(x)
    assert y[2] == 0
    assert np.all(np.sign(y) == np.sign(x))
    assert np.all(np.diff(y) > 0)
    np.testing.assert_allclose(slog(-x), -y)


def _row(**over):
    base = {f: 0 for f in RAW_FEATURES}
    base.update(LIMIT_BAL=100000, SEX=1, EDUCATION=2, MARRIAGE=1, AGE=30)
    base.update(over)
    return pd.DataFrame([base])


def test_engineer_adds_features_without_mutating_input():
    X = _row(BILL_AMT1=50000, BILL_AMT6=20000, PAY_AMT1=5000, PAY_1=2, PAY_2=1, PAY_3=-1)
    before = X.copy()
    out = engineer(X)
    pd.testing.assert_frame_equal(X, before)
    r = out.iloc[0]
    assert r["UTIL_1"] == 0.5
    assert r["PAY_RATIO_1"] == 0.1
    assert r["MONTHS_LATE"] == 2
    assert r["MAX_DELAY"] == 2
    assert r["BILL_TREND"] == 30000
    assert r["TOTAL_PAID_6M"] == 5000


def test_engineer_pay_ratio_safe_for_zero_or_negative_bill():
    out = engineer(_row(BILL_AMT1=-300, PAY_AMT1=200))
    assert np.isfinite(out["PAY_RATIO_1"]).all()
    assert out.iloc[0]["PAY_RATIO_1"] == 200
