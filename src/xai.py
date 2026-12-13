"""LIME + SHAP explanation pipeline (shared by the evaluation scripts and the Streamlit app).

Scope follows course Ch19 (LIME) and Ch20 (SHAP):
  * SHAP  = the basic Shapley value of course Ch20 Sections 2.2-2.4, implemented from scratch
            (no shap explainer): v(S) = average model output with the features in S taken from x
            and the rest filled from background rows; each feature's value is its marginal
            contribution averaged over orderings of the features. 23 features have 23! orderings,
            so we average over a fixed, seeded sample of orderings (each paired with its reverse).
            Every ordering's contributions sum exactly to f(x) - v(empty), so local accuracy
            (baseline + sum(phi) == model output) holds exactly.
  * LIME  = perturb around x, query the black box, fit a weighted linear surrogate,
            report local fidelity R^2 (exp.score) and surrogate vs black-box prediction.
Both explain the SAME number, on the same scale:
  scale="probability": P(default | x)
  scale="logodds"    : log(P / (1 - P)), the scale on which LightGBM adds up its trees
"""
from __future__ import annotations

import numpy as np
import pandas as pd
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
        self.n_orderings, self.seed = 200, seed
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
    def shap_explain(self, x: pd.DataFrame, n_orderings: int | None = None, seed: int | None = None) -> dict:
        """Basic Shapley values (course Ch20, Section 2.3):
        1. background rows B; 2. v(S) = mean over b in B of f(x_S, b_rest);
        3. take an ordering, add features one at a time, record each change in v;
        4. average each feature's changes over the orderings; 5. check baseline + sum = f(x)."""
        x = x[RAW_FEATURES]
        phi, base = basic_shapley(self.output, x.to_numpy(float)[0], self.background.to_numpy(float),
                                  n_orderings or self.n_orderings, self.seed if seed is None else seed)
        model_out = float(self.output(x)[0])
        recon = float(base + phi.sum())
        return {"phi": pd.Series(phi, index=RAW_FEATURES), "base_value": base,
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


def basic_shapley(f, x: np.ndarray, background: np.ndarray, n_orderings: int = 200, seed: int = 42,
                  chunk: int = 50):
    """Shapley values by averaging marginal contributions over orderings (Ch20 Section 2.3).

    f          : function mapping an (n, p) array to the output being explained
    x          : the client, shape (p,)
    background : rows used to fill features that are not yet "known", shape (m, p)
    Orderings are drawn at random (fixed seed) in pairs: an ordering and its reverse.
    Returns (phi, baseline) with baseline = v(empty) = average output over the background.
    """
    rng = np.random.default_rng(seed)
    p = len(x)
    half = [rng.permutation(p) for _ in range(n_orderings // 2)]
    orders = half + [o[::-1] for o in half]
    phi = np.zeros(p)
    base = None
    for start in range(0, len(orders), chunk):
        block = orders[start:start + chunk]
        keep = np.zeros((len(block), p + 1, p), dtype=bool)        # keep[o, k, j]: feature j known after k steps
        for i, o in enumerate(block):
            for k in range(p):
                keep[i, k + 1:, o[k]] = True
        X = np.where(keep[:, :, None, :], x, background[None, None, :, :])   # (orders, p+1, m, p)
        v = np.asarray(f(X.reshape(-1, p))).reshape(len(block), p + 1, len(background)).mean(2)
        steps = np.diff(v, axis=1)                                   # marginal contribution of the k-th added feature
        for i, o in enumerate(block):
            phi[o] += steps[i]
        base = float(v[0, 0])
    return phi / len(orders), base


def agreement(lime_contrib: pd.Series, phi: pd.Series, k: int = 3) -> dict:
    """Top-k feature agreement (|shared| / k) and sign agreement on the shared features."""
    top_l = list(lime_contrib.abs().sort_values(ascending=False).index[:k])
    top_s = list(phi.abs().sort_values(ascending=False).index[:k])
    shared = [f for f in top_l if f in top_s]
    same_sign = [f for f in shared if np.sign(lime_contrib[f]) == np.sign(phi[f])]
    return {"top_lime": top_l, "top_shap": top_s, "shared": shared,
            "topk_agreement": len(shared) / k,
            "directional_agreement": (len(same_sign) / len(shared)) if shared else np.nan}
