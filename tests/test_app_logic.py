"""Input validation, value formatting and JSON export used by the app (src/app_logic.py)."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from app_logic import build_assessment_report, nice_value, validate
from common import RAW_FEATURES


# ------------------------------------------------------------------ validation (TESTING.md step 6)
def test_valid_client_has_no_errors_or_warnings(low_risk_client, meta):
    assert validate(low_risk_client, meta["ranges"]) == ([], [])


def test_every_test_split_client_passes_validation(test_split, meta):
    """Real held-out clients (what the Random button loads) must never be rejected."""
    for row in test_split[RAW_FEATURES].head(500).to_dict("records"):
        errors, _ = validate(row, meta["ranges"])
        assert errors == []


@pytest.mark.parametrize("field,value,msg", [
    ("LIMIT_BAL", 0, "Credit limit"),
    ("AGE", 15, "Age"),
    ("AGE", 110, "Age"),
    ("PAY_AMT3", -1, "negative"),
])
def test_invalid_inputs_are_errors(low_risk_client, meta, field, value, msg):
    low_risk_client[field] = value
    errors, _ = validate(low_risk_client, meta["ranges"])
    assert any(msg in e for e in errors)


def test_out_of_training_range_is_a_warning_not_an_error(low_risk_client, meta):
    low_risk_client["LIMIT_BAL"] = 2_000_000
    errors, warnings = validate(low_risk_client, meta["ranges"])
    assert errors == []
    assert len(warnings) == 1 and "extrapolation" in warnings[0]


# ------------------------------------------------------------------ formatting
@pytest.mark.parametrize("f,v,expected", [
    ("PAY_2", 2, "2 months late"),
    ("PAY_1", -1, "Paid in full"),
    ("SEX", 2, "Female"),
    ("EDUCATION", 1, "Graduate school"),
    ("AGE", 41.0, "41"),
    ("LIMIT_BAL", 30000, "NT$ 30,000"),
])
def test_nice_value(f, v, expected):
    assert nice_value(f, v) == expected


# ------------------------------------------------------------------ JSON export (TESTING.md step 7)
def _fake_results(p_default=0.33):
    phi = pd.Series(np.linspace(-0.05, 0.08, len(RAW_FEATURES)), index=RAW_FEATURES)
    contrib = pd.Series(phi.to_numpy()[::-1], index=RAW_FEATURES)
    S = {"phi": phi, "p_default": p_default, "base_value": 0.21, "reconstructed": p_default,
         "model_output": p_default, "abs_error": 0.0}
    L = {"contrib": contrib, "fidelity_r2": 0.58, "blackbox_pred": p_default, "surrogate_pred": 0.39}
    A = {"topk_agreement": 2 / 3, "directional_agreement": np.float64(1.0), "shared": ["PAY_AMT6", "PAY_AMT5"]}
    return S, L, A


def test_report_has_documented_fields_and_is_json_serialisable(low_risk_client):
    S, L, A = _fake_results()
    r = build_assessment_report(low_risk_client, S, L, A, threshold=0.285,
                                generated_at=datetime(2026, 1, 2, 3, 4, 5))
    json.dumps(r)                                              # raises if any numpy type slipped through
    assert r["generated_at"] == "2026-01-02T03:04:05"
    assert set(r["client"]["raw_features"]) == set(RAW_FEATURES)
    assert r["prediction"]["default_probability"] == 0.33
    assert r["prediction"]["review_flag"] is True
    assert len(r["shap"]["top_5"]) == 5 and len(r["lime"]["top_5"]) == 5
    assert r["shap"]["top_5"][0]["feature"] == "PAY_AMT6"     # largest |phi|
    assert r["lime"]["surrogate_gap"] == pytest.approx(0.06)
    assert r["agreement"]["top3_agreement"] == pytest.approx(2 / 3)


def test_report_flag_below_threshold_and_nan_direction(low_risk_client):
    S, L, A = _fake_results(p_default=0.04)
    A["directional_agreement"] = np.nan
    r = build_assessment_report(low_risk_client, S, L, A, threshold=0.285)
    assert r["prediction"]["review_flag"] is False
    assert r["agreement"]["directional_agreement"] is None
    json.dumps(r)
