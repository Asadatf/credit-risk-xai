"""Step 5 - Tune LIME's own settings on the same 30 test rows (LIME has hyper-parameters too).

Ch19: the zone / kernel width decides how 'local' LIME is; a step-like black box (trees) gives
low R^2 when the zone is wide.  We also test treating PAY_x as categories, as the EDA suggested.
SHAP is fixed (exact), so SHAP-LIME agreement is a fair yardstick across LIME settings.
"""
import itertools, json
import joblib, numpy as np, pandas as pd
from common import ART, RAW_FEATURES, RES
from xai import Explainers, agreement

OUT = RES / "explanations"
model = joblib.load(ART / "model.joblib")
train = pd.read_csv(ART / "train_split.csv"); test = pd.read_csv(ART / "test_split.csv")
exs = {sc: Explainers(model, train[RAW_FEATURES], scale=sc) for sc in ["probability", "logodds"]}
rows_idx = pd.read_csv(OUT / "eval_rows.csv", index_col=0).index
default_kw = 0.75 * np.sqrt(len(RAW_FEATURES))
configs = [(sc, m, kw, pc) for sc in ["probability", "logodds"] for m in ["continuous", "discretized"]
           for pc in [False, True] for kw in [default_kw, 2.0, 1.0, 0.5]]
shap_cache = {(sc, i): exs[sc].shap_explain(test.loc[[i], RAW_FEATURES].astype(float)) for sc in exs for i in rows_idx}
res = []
for sc, mode, kw, pc in configs:
    ex = exs[sc]
    for i in rows_idx:
        x = test.loc[[i], RAW_FEATURES].astype(float)
        l = ex.lime_explain(x, seed=0, mode=mode, kernel_width=kw, pay_categorical=pc)
        a = agreement(l["contrib"], shap_cache[(sc, i)]["phi"])
        res.append({"scale": sc, "mode": mode, "kernel_width": round(kw, 2), "pay_categorical": pc, "row": i,
                    "r2": l["fidelity_r2"], "gap": abs(l["surrogate_pred"] - l["blackbox_pred"]),
                    "top3": a["topk_agreement"], "dir": a["directional_agreement"]})
    d = pd.DataFrame(res[-len(rows_idx):])
    print(sc, mode, round(kw, 2), pc, d[["r2", "gap", "top3", "dir"]].mean().round(3).to_dict(), flush=True)
df = pd.DataFrame(res); df.to_csv(OUT / "lime_settings_runs.csv", index=False)
summ = (df.groupby(["scale", "mode", "pay_categorical", "kernel_width"])[["r2", "gap", "top3", "dir"]]
        .agg(["mean", "median"]).round(4))
summ.to_csv(OUT / "lime_settings_summary.csv"); print(summ.to_string())
