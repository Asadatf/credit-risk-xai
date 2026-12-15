"""Pure (Streamlit-free) logic used by the app: input validation, value formatting and the JSON export.

Kept out of app.py so it can be unit-tested without starting Streamlit or loading the model.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from common import BILL, CODES, LABELS, PAMT, PAY, PAY_CODES, RAW_FEATURES

MIN_AGE, MAX_AGE = 18, 100


def nice_value(f: str, v) -> str:
    """Human-readable value of feature f (code meanings for categorical fields, NT$ for amounts)."""
    v = int(v)
    if f in PAY:
        return PAY_CODES[v]
    if f in CODES:
        return CODES[f][v]
    if f == "AGE":
        return f"{v}"
    return f"NT$ {v:,}"


def validate(c: dict, ranges: dict) -> tuple[list[str], list[str]]:
    """Check one client file.

    errors   : values the model must not be asked about (the app shows no prediction).
    warnings : values outside the range seen in training (the app predicts but flags extrapolation).
    ranges   : {feature: [min, max]} from artifacts/model_meta.json.
    """
    errors, warnings = [], []
    if c["LIMIT_BAL"] <= 0:
        errors.append("Credit limit must be greater than 0.")
    if not MIN_AGE <= c["AGE"] <= MAX_AGE:
        errors.append(f"Age must be between {MIN_AGE} and {MAX_AGE}.")
    if any(c[a] < 0 for a in PAMT):
        errors.append("Amounts paid can't be negative.")
    for k in ["LIMIT_BAL", "AGE"] + BILL + PAMT:
        lo, hi = ranges[k]
        if not lo <= c[k] <= hi:
            warnings.append(f"{LABELS[k]} = {c[k]:,} is outside the range seen in training ({lo:,.0f} to {hi:,.0f}); "
                            "the prediction there is an extrapolation.")
    return errors, warnings


def _top(series: pd.Series, k: int) -> list[dict]:
    idx = series.abs().sort_values(ascending=False).index[:k]
    return [{"feature": f, "label": LABELS[f], "contribution_probability_points": float(series[f])} for f in idx]


def build_assessment_report(c: dict, shap_res: dict, lime_res: dict, agree: dict, threshold: float,
                            generated_at: datetime | None = None) -> dict:
    """Everything needed to audit one assessment, as plain JSON-serialisable types."""
    generated_at = generated_at or datetime.now()
    return {
        "generated_at": generated_at.isoformat(timespec="seconds"),
        "client": {
            "raw_features": {f: int(c[f]) for f in RAW_FEATURES},
            "display_values": {LABELS[f]: nice_value(f, c[f]) for f in RAW_FEATURES},
        },
        "prediction": {
            "default_probability": float(shap_res["p_default"]),
            "baseline_probability": float(shap_res["base_value"]),
            "threshold": float(threshold),
            "review_flag": bool(shap_res["p_default"] >= threshold),
        },
        "shap": {
            "reconstructed": float(shap_res["reconstructed"]),
            "model_output": float(shap_res["model_output"]),
            "abs_error": float(shap_res["abs_error"]),
            "top_5": _top(shap_res["phi"], 5),
        },
        "lime": {
            "fidelity_r2": float(lime_res["fidelity_r2"]),
            "blackbox_pred": float(lime_res["blackbox_pred"]),
            "surrogate_pred": float(lime_res["surrogate_pred"]),
            "surrogate_gap": float(abs(lime_res["surrogate_pred"] - lime_res["blackbox_pred"])),
            "top_5": _top(lime_res["contrib"], 5),
        },
        "agreement": {
            "top3_agreement": float(agree["topk_agreement"]),
            "directional_agreement": (None if pd.isna(agree["directional_agreement"])
                                      else float(agree["directional_agreement"])),
            "shared_top_features": list(agree["shared"]),
        },
    }
