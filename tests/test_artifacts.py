"""Regression tests on the saved artifacts: the numbers documented in README.md / TESTING.md must still come out.

These load the real LightGBM model and explainers, so they also catch a broken pickle or a dependency upgrade
that silently changes predictions.
"""
from pathlib import Path

import joblib
import pytest
from sklearn.metrics import roc_auc_score

from common import RAW_FEATURES

ROOT = Path(__file__).resolve().parents[1]
LATE_CLIENT = 2154


@pytest.fixture(scope="module")
def explainers():
    return joblib.load(ROOT / "artifacts" / "explainers.joblib")


@pytest.fixture(scope="module")
def late_client(test_split):
    return test_split.loc[[LATE_CLIENT], RAW_FEATURES].astype(float)


def test_threshold_matches_report(meta):
    assert meta["threshold"] == pytest.approx(0.285)
    assert meta["features"] == RAW_FEATURES


def test_test_set_auc_reproduces_reported_value(test_split):
    model = joblib.load(ROOT / "artifacts" / "model.joblib")
    p = model.predict_proba(test_split[RAW_FEATURES])[:, 1]
    assert roc_auc_score(test_split["default"], p) == pytest.approx(0.7811, abs=1e-3)


def test_late_preset_shap(explainers, late_client):
    s = explainers.shap_explain(late_client)
    assert s["p_default"] == pytest.approx(0.3312, abs=5e-4)       # TESTING.md step 1: "Expect 33%"
    assert s["base_value"] == pytest.approx(0.2119, abs=5e-4)
    assert s["abs_error"] < 1e-9                                  # local accuracy
    assert s["phi"].abs().idxmax() == "PAY_2"                     # top reason: Aug repayment status
    assert s["phi"]["PAY_2"] > 0                                  # ... and it raises the risk


def test_late_preset_lime_and_agreement(explainers, late_client):
    from xai import agreement
    s = explainers.shap_explain(late_client)
    l = explainers.lime_explain(late_client, seed=0)
    assert l["fidelity_r2"] == pytest.approx(0.576, abs=0.01)     # TESTING.md step 5
    assert l["blackbox_pred"] == pytest.approx(s["p_default"], abs=1e-9)
    a = agreement(l["contrib"], s["phi"])
    assert a["topk_agreement"] == pytest.approx(2 / 3)
    assert a["directional_agreement"] == 1


def test_low_preset_is_low_risk(explainers, low_risk_client, meta):
    import pandas as pd
    x = pd.DataFrame([low_risk_client])[RAW_FEATURES].astype(float)
    p = explainers.predict_proba(x)[0, 1]
    assert p < 0.10                                               # TESTING.md step 2: "about 4%"
    assert p < meta["threshold"]


def test_paying_august_in_full_lowers_risk(explainers, late_client, meta):
    """TESTING.md step 4: Late preset with Aug -> 'Paid in full' drops below the review threshold."""
    edited = late_client.copy()
    edited["PAY_2"] = -1
    before = explainers.predict_proba(late_client)[0, 1]
    after = explainers.predict_proba(edited)[0, 1]
    assert after < before
    assert after < meta["threshold"]
