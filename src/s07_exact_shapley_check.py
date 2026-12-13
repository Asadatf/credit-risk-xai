"""Exact Shapley values from the general definition (course Ch20, Section 2.4), computed by brute force.

For one client x and a background sample B, the value of a coalition S is
    v(S) = average over b in B of f(x_S, b_notS)     (missing features filled from background data)
and each feature's Shapley value is
    phi_j = sum over S not containing j of |S|! (p-|S|-1)! / p!  * [v(S u {j}) - v(S)].
With p = 23 features this enumerates all 2^23 = 8,388,608 coalitions.
The result is compared with shap.TreeExplainer on the same background, which the app uses.
"""
import json, math, sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd, shap

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, RES, RAW_FEATURES, SEED

N_BG, CLIENT = 10, 2154
model = joblib.load(ART / "model.joblib")
train = pd.read_csv(ART / "train_split.csv"); test = pd.read_csv(ART / "test_split.csv")
B = train[RAW_FEATURES].sample(N_BG, random_state=SEED).to_numpy(float)
x = test.loc[CLIENT, RAW_FEATURES].to_numpy(float)
p = len(RAW_FEATURES); n = 1 << p
f = lambda X: model.predict_proba(pd.DataFrame(X, columns=RAW_FEATURES))[:, 1]

t0 = time.time()
bits = (1 << np.arange(p))
v = np.empty(n)
CH = 1 << 15
for start in range(0, n, CH):
    masks = np.arange(start, start + CH)
    keep = (masks[:, None] & bits) > 0                       # (CH, p): True = feature taken from x
    X = np.where(keep[:, None, :], x, B[None, :, :])        # (CH, N_BG, p)
    v[start:start + CH] = f(X.reshape(-1, p)).reshape(CH, N_BG).mean(1)
size = np.array([bin(m).count("1") for m in range(n)])
w = np.array([math.factorial(s) * math.factorial(p - s - 1) / math.factorial(p) for s in range(p)])
allm = np.arange(n)
phi = np.empty(p)
for j in range(p):
    S = allm[(allm >> j) & 1 == 0]
    phi[j] = np.sum(w[size[S]] * (v[S | (1 << j)] - v[S]))
secs = time.time() - t0

expl = shap.TreeExplainer(model, data=pd.DataFrame(B, columns=RAW_FEATURES),
                          feature_perturbation="interventional", model_output="probability")
tree = expl(pd.DataFrame([x], columns=RAW_FEATURES)).values[0]
out = {
    "client": CLIENT, "features": p, "coalitions": n, "background_rows": N_BG, "seconds": round(secs, 1),
    "baseline_v_empty": float(v[0]), "prediction_v_full": float(v[-1]),
    "sum_phi_plus_baseline": float(v[0] + phi.sum()),
    "max_abs_diff_exact_vs_treeexplainer": float(np.abs(phi - tree).max()),
    "phi_exact": dict(zip(RAW_FEATURES, map(float, phi))),
    "phi_treeexplainer": dict(zip(RAW_FEATURES, map(float, tree))),
}
(RES / "explanations").mkdir(parents=True, exist_ok=True)
json.dump(out, open(RES / "explanations" / "exact_shapley_check.json", "w"), indent=1)
print({k: out[k] for k in list(out)[:9]})
