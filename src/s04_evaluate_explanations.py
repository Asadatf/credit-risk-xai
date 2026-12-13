"""Step 4 - Evaluate the explanation pipeline on 30 random held-out test rows.

For each row: LIME fidelity R^2, SHAP reconstruction error, top-3 agreement, directional agreement.
Run for BOTH LIME variants (package default = discretized bins, course-style = continuous slopes)
so we can choose the one to show in the app with evidence.
Then: pick three representative cases and a 5-seed LIME stability check.
"""
import json

import joblib
import numpy as np
import pandas as pd

from common import ART, RAW_FEATURES, RES
from xai import Explainers, agreement

OUT = RES / "explanations"; OUT.mkdir(parents=True, exist_ok=True)
model = joblib.load(ART / "model.joblib")
train = pd.read_csv(ART / "train_split.csv"); test = pd.read_csv(ART / "test_split.csv")
ex = Explainers(model, train[RAW_FEATURES])
import os
sample = test.sample(3 if os.environ.get("SMOKE") else 30, random_state=2026)
sample.to_csv(OUT / "eval_rows.csv")

rows = []
for mode in ["discretized", "continuous"]:
    for idx, r in sample.iterrows():
        x = r[RAW_FEATURES].to_frame().T.astype(float)
        s = ex.shap_explain(x)
        l = ex.lime_explain(x, seed=0, mode=mode)
        a = agreement(l["contrib"], s["phi"])
        rows.append({"lime_mode": mode, "row": idx, "y_true": int(r["default"]), "p_default": s["model_output"],
                     "lime_r2": l["fidelity_r2"], "lime_surrogate_pred": l["surrogate_pred"],
                     "lime_vs_blackbox_gap": abs(l["surrogate_pred"] - l["blackbox_pred"]),
                     "shap_base": s["base_value"], "shap_recon": s["reconstructed"], "shap_abs_err": s["abs_error"],
                     "top3_agreement": a["topk_agreement"], "dir_agreement": a["directional_agreement"],
                     "top_lime": "|".join(a["top_lime"]), "top_shap": "|".join(a["top_shap"])})
    print(mode, "done", flush=True)

ev = pd.DataFrame(rows)
ev.to_csv(OUT / "eval_30.csv", index=False)
stats_cols = ["lime_r2", "lime_vs_blackbox_gap", "shap_abs_err", "top3_agreement", "dir_agreement"]
summ = ev.groupby("lime_mode")[stats_cols].agg(["mean", "median", "std", "min", "max"]).round(4)
summ.to_csv(OUT / "eval_summary.csv")
print(summ.T.to_string())

# ------------------------------------------------ choose the LIME variant for the app
m = ev.groupby("lime_mode")[["lime_r2", "top3_agreement"]].mean()
chosen = m["lime_r2"].idxmax()
evc = ev[ev.lime_mode == chosen].reset_index(drop=True)

# ------------------------------------------------ representative cases
hi = evc.assign(s=evc.lime_r2 + evc.top3_agreement).sort_values("s", ascending=False).iloc[0]
lo = evc.sort_values("lime_r2").iloc[0]
dis = evc.sort_values(["top3_agreement", "dir_agreement", "lime_r2"]).iloc[0]
cases = {"high_fidelity_strong_agreement": hi.to_dict(), "low_fidelity": lo.to_dict(),
         "strong_disagreement": dis.to_dict()}

# ------------------------------------------------ seed stability (5 seeds, one observation: the low-fidelity case)
stab_row = int(lo["row"])
x = test.loc[[stab_row], RAW_FEATURES].astype(float)
seed_rows = []
for seed in [0, 1, 2, 3, 4]:
    l = ex.lime_explain(x, seed=seed, mode=chosen)
    top = l["contrib"].abs().sort_values(ascending=False)
    seed_rows.append({"seed": seed, "r2": l["fidelity_r2"], "top1": top.index[0], "top2": top.index[1],
                      "top3": top.index[2], **{f"w_{f}": l["contrib"][f] for f in RAW_FEATURES}})
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(OUT / "seed_stability.csv", index=False)
wcols = [c for c in seeds if c.startswith("w_")]
spread = pd.DataFrame({"mean": seeds[wcols].mean(), "std": seeds[wcols].std()})
spread["cv_pct"] = (spread["std"] / spread["mean"].abs() * 100).round(1)
spread = spread.reindex(spread["mean"].abs().sort_values(ascending=False).index).head(8)
spread.round(4).to_csv(OUT / "seed_stability_spread.csv")
# also run on the high-fidelity case for contrast
x2 = test.loc[[int(hi["row"])], RAW_FEATURES].astype(float)
tops2 = [tuple(ex.lime_explain(x2, seed=s, mode=chosen)["contrib"].abs().sort_values(ascending=False).index[:3]) for s in range(5)]

out = {"chosen_lime_mode": chosen, "mode_means": m.round(4).to_dict(), "cases": cases,
       "stability_row": stab_row, "stability_top3_sets": seeds[["top1", "top2", "top3"]].values.tolist(),
       "stability_r2": seeds["r2"].round(4).tolist(),
       "stability_top3_identical_all_seeds": len({tuple(sorted(t)) for t in seeds[["top1", "top2", "top3"]].values.tolist()}) == 1,
       "contrast_row": int(hi["row"]), "contrast_top3_sets": [list(t) for t in tops2]}
(OUT / "explanation_findings.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps(out, indent=2, default=str))
