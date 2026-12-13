"""Step 6 - Build the explainers once and save them, so the app only loads files (no training at request time)."""
import json
import joblib
import pandas as pd
from common import ART, RAW_FEATURES
from xai import Explainers

model = joblib.load(ART / "model.joblib")
train = pd.read_csv(ART / "train_split.csv")
ex = Explainers(model, train[RAW_FEATURES], scale="probability", lime_mode="continuous")
joblib.dump(ex, ART / "explainers.joblib", compress=3)
meta = json.loads((ART / "model_meta.json").read_text())
meta["explainer"] = {"shap": "basic Shapley values (Ch20 2.3): average marginal contribution over 200 seeded orderings (100 + reverses), missing features filled from 100 background clients, probability scale",
                     "lime": "LimeTabularExplainer, regression on P(default), continuous features, kernel width default (0.75*sqrt(23)), 5000 samples, seed 0",
                     "shap_baseline": float(ex.shap_explain(train[RAW_FEATURES].iloc[[0]])["base_value"])}
(ART / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))
print("saved", meta["explainer"])
