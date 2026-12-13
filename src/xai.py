"""LIME + SHAP explanation pipeline (shared by the evaluation scripts and the Streamlit app).

Scope follows course Ch19 (LIME) and Ch20 (SHAP):
  * SHAP  = interventional Shapley values computed exactly by TreeSHAP
            (shap.TreeExplainer(model, data=X_background)), checked with local accuracy:
            baseline + sum(phi) == model output.
  * LIME  = perturb around x, query the black box, fit a weighted linear surrogate,
            report local fidelity R^2 (exp.score) and surrogate vs black-box prediction.
Both explain the SAME number, on the same scale:
  scale="probability": P(default | x)
  scale="logodds"    : log(P / (1 - P)), the scale on which LightGBM adds up its trees
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from common import CAT, PAY, RAW_FEATURES

CAT_IDX = [RAW_FEATURES.index(c) for c in CAT]
PAY_IDX = [RAW_FEATURES.index(c) for c in PAY]
EPS = 1e-6
SCALE_TEXT = {"probability": "probability of default (0 to 1)",
              "logodds": "log-odds of default (0 = 50/50; +1 multiplies the odds by e = 2.72)"}


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Explainers:
    def __init__(self, model, X_train: pd.DataFrame, n_background: int = 100, seed: int = 42,
                 scale: str = "probability", lime_mode: str = "continuous",
                 kernel_width: float | None = None, pay_categorical: bool = False):
        self.model, self.scale = model, scale
        self.X_train = X_train[RAW_FEATURES]
        self.lime_mode, self.kernel_width, self.pay_categorical = lime_mode, kernel_width, pay_categorical
        # background sample: defines the "average client" (baseline). 100 rows = shap's default cap.
        self.background = self.X_train.sample(n_background, random_state=seed)
        self.shap_explainer = shap.TreeExplainer(
            model, data=self.background, feature_perturbation="interventional",
            model_output="probability" if scale == "probability" else "raw")
        self.output_scale = SCALE_TEXT[scale]

    # ------------------------------------------------------------------ black box
    def _df(self, X):
        return X[RAW_FEATURES] if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=RAW_FEATURES)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(self._df(X))

    def output(self, X) -> np.ndarray:
        """The number being explained, on the chosen scale."""
        p = self.predict_proba(X)[:, 1]
        return p if self.scale == "probability" else logit(p)

    # ------------------------------------------------------------------ SHAP
    def shap_explain(self, x: pd.DataFrame) -> dict:
        x = x[RAW_FEATURES]
        sv = self.shap_explainer(x)
        values = np.asarray(sv.values)[0]
        base = float(np.asarray(sv.base_values).ravel()[0])
        model_out = float(self.output(x)[0])
        recon = float(base + values.sum())
        return {"phi": pd.Series(values, index=RAW_FEATURES), "base_value": base,
                "reconstructed": recon, "model_output": model_out, "abs_error": abs(recon - model_out),
                "p_default": float(self.predict_proba(x)[0, 1]), "scale": self.output_scale}

    # ------------------------------------------------------------------ LIME
    def lime_explain(self, x: pd.DataFrame, seed: int = 0, num_samples: int = 5000,
                     mode: str | None = None, kernel_width: float | None = None,
                     pay_categorical: bool | None = None) -> dict:
        mode = mode or self.lime_mode
        kernel_width = self.kernel_width if kernel_width is None else kernel_width
        pay_categorical = self.pay_categorical if pay_categorical is None else pay_categorical
        cat_idx = CAT_IDX + (PAY_IDX if pay_categorical else [])
        explainer = LimeTabularExplainer(
            self.X_train.values, feature_names=RAW_FEATURES, mode="regression",
            categorical_features=cat_idx, kernel_width=kernel_width,
            discretize_continuous=(mode == "discretized"),
            sample_around_instance=(mode == "continuous"), random_state=seed)
        row = x[RAW_FEATURES].values[0].astype(float)
        exp = explainer.explain_instance(row, self.output, num_features=len(RAW_FEATURES),
                                         num_samples=num_samples)
        weights = pd.Series(0.0, index=RAW_FEATURES)
        amap = exp.as_map()[1]
        for j, w in amap:
            weights.iloc[j] = w
        if mode == "continuous":
            # weight = slope per 1 std of the feature; local contribution at x = slope * (x - mean)/std
            # (same idea as SHAP: how far this client's value pushes away from the typical client)
            sc = explainer.scaler
            z = (row - sc.mean_) / sc.scale_
            z[cat_idx] = 1.0
            contrib = weights * z
        else:
            contrib = weights          # bin weight = effect of x being in its bin vs not
        rules = {RAW_FEATURES[j]: name for (name, _), (j, _) in zip(exp.as_list(), amap)}
        return {"weights": weights, "contrib": contrib, "rules": rules,
                "fidelity_r2": float(exp.score), "surrogate_pred": float(np.ravel(exp.local_pred)[0]),
                "blackbox_pred": float(exp.predicted_value), "intercept": float(exp.intercept[1]),
                "mode": mode, "scale": self.output_scale}


def agreement(lime_contrib: pd.Series, phi: pd.Series, k: int = 3) -> dict:
    """Top-k feature agreement (|shared| / k) and sign agreement on the shared features."""
    top_l = list(lime_contrib.abs().sort_values(ascending=False).index[:k])
    top_s = list(phi.abs().sort_values(ascending=False).index[:k])
    shared = [f for f in top_l if f in top_s]
    same_sign = [f for f in shared if np.sign(lime_contrib[f]) == np.sign(phi[f])]
    return {"top_lime": top_l, "top_shap": top_s, "shared": shared,
            "topk_agreement": len(shared) / k,
            "directional_agreement": (len(same_sign) / len(shared)) if shared else np.nan}
