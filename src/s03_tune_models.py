"""Step 3 - Tune an interpretable baseline and black-box models, pick one, test it once.

Models (all tuned with RandomizedSearchCV, 5-fold stratified CV, ROC-AUC, training split only):
  interpretable : Logistic Regression (one-hot + signed-log + scaling inside a Pipeline)
                  Decision Tree (shallow, readable)
  black box     : Random Forest, XGBoost, LightGBM, MLP
Every tried hyper-parameter combination is saved -> results/experiments/tuning_<model>.csv
The held-out test split (20%) is used exactly once, after the final model is chosen.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import ART, BILL, CAT, PAMT, PAY, RAW_FEATURES, RES, SEED, load, slog

OUT = RES / "experiments"; OUT.mkdir(parents=True, exist_ok=True)
ART.mkdir(exist_ok=True)
X, y = load()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
import os
SMOKE = bool(os.environ.get("SMOKE"))
if SMOKE:
    X_tr, y_tr = X_tr.iloc[:3000], y_tr.iloc[:3000]
cv = StratifiedKFold(2 if SMOKE else 5, shuffle=True, random_state=SEED)
MONEY = ["LIMIT_BAL"] + BILL + PAMT

linear_prep = ColumnTransformer([
    ("oh", OneHotEncoder(handle_unknown="ignore"), CAT + PAY),
    ("log", Pipeline([("slog", FunctionTransformer(slog)), ("sc", StandardScaler())]), MONEY),
    ("age", StandardScaler(), ["AGE"]),
])
mlp_prep = ColumnTransformer([
    ("oh", OneHotEncoder(handle_unknown="ignore"), CAT),
    ("log", Pipeline([("slog", FunctionTransformer(slog)), ("sc", StandardScaler())]), MONEY),
    ("num", StandardScaler(), ["AGE"] + PAY),
])

spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
searches = {
    "logistic_regression": ("interpretable", Pipeline([("prep", linear_prep), ("m", LogisticRegression(max_iter=5000, solver="saga"))]),
        {"m__C": loguniform(1e-3, 10), "m__l1_ratio": [0.0, 1.0], "m__class_weight": [None, "balanced"]}, 30),
    "decision_tree": ("interpretable", DecisionTreeClassifier(random_state=SEED),
        {"max_depth": randint(2, 9), "min_samples_leaf": randint(20, 400), "criterion": ["gini", "entropy"],
         "class_weight": [None, "balanced"]}, 40),
    "random_forest": ("black box", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        {"max_depth": [None, 8, 12, 16], "min_samples_leaf": randint(5, 100), "max_features": uniform(0.1, 0.6),
         "class_weight": [None, "balanced_subsample"]}, 25),
    "xgboost": ("black box", XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=-1, eval_metric="auc"),
        {"n_estimators": randint(200, 900), "learning_rate": loguniform(0.01, 0.2), "max_depth": randint(2, 7),
         "min_child_weight": randint(1, 30), "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.4, 0.6),
         "reg_lambda": loguniform(0.1, 20), "reg_alpha": loguniform(1e-3, 5), "scale_pos_weight": [1.0, spw]}, 40),
    "lightgbm": ("black box", LGBMClassifier(random_state=SEED, verbose=-1, subsample_freq=1),
        {"n_estimators": randint(200, 900), "learning_rate": loguniform(0.01, 0.2), "num_leaves": randint(4, 48),
         "min_child_samples": randint(10, 200), "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.4, 0.6),
         "reg_lambda": loguniform(0.1, 20), "is_unbalance": [False, True]}, 40),
    "mlp": ("black box", Pipeline([("prep", mlp_prep), ("m", MLPClassifier(max_iter=300, early_stopping=True, random_state=SEED))]),
        {"m__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)], "m__alpha": loguniform(1e-5, 1e-1),
         "m__learning_rate_init": loguniform(1e-4, 1e-2)}, 15),
}

summary, best_models = [], {}
for name, (kind, est, grid, n_iter) in searches.items():
    t = time.time()
    rs = RandomizedSearchCV(est, grid, n_iter=2 if SMOKE else n_iter, scoring="roc_auc", cv=cv, random_state=SEED,
                            n_jobs=-1, return_train_score=True, refit=True)
    rs.fit(X_tr, y_tr)
    trials = pd.DataFrame(rs.cv_results_)
    keep = [c for c in trials if c.startswith("param_")] + ["mean_test_score", "std_test_score", "mean_train_score", "rank_test_score"]
    trials[keep].sort_values("rank_test_score").to_csv(OUT / f"tuning_{name}.csv", index=False)
    i = rs.best_index_
    summary.append({"model": name, "kind": kind, "trials": n_iter,
                    "cv_auc": round(rs.best_score_, 4), "cv_std": round(trials.std_test_score[i], 4),
                    "train_auc": round(trials.mean_train_score[i], 4),
                    "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()},
                    "minutes": round((time.time() - t) / 60, 1)})
    best_models[name] = rs.best_estimator_
    print({k: v for k, v in summary[-1].items()}, flush=True)

comp = pd.DataFrame(summary).sort_values("cv_auc", ascending=False)
comp.to_csv(OUT / "model_comparison_cv.csv", index=False)

# ------------------------------------------------ choose: best black box by CV AUC (tree-based preferred for TreeSHAP)
bb = comp[comp.kind == "black box"]
tree_bb = bb[bb.model.isin(["random_forest", "xgboost", "lightgbm"])]
final_name = tree_bb.iloc[0].model
# if the MLP beat every tree model by a clear margin (> 1 std) we would note it in the report
note = ""
if bb.iloc[0].model == "mlp" and bb.iloc[0].cv_auc - tree_bb.iloc[0].cv_auc > tree_bb.iloc[0].cv_std:
    note = "MLP was clearly better on CV but tree model kept for exact, fast TreeSHAP."
final = best_models[final_name]

# decision threshold chosen on OUT-OF-FOLD training predictions (never on test): maximise F1
oof = cross_val_predict(final, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
ths = np.linspace(0.05, 0.95, 181)
f1s = [f1_score(y_tr, oof >= t) for t in ths]
thr = float(ths[int(np.argmax(f1s))])

# ------------------------------------------------ held-out test: every model scored once, for the trade-off table
test_rows = []
for name, m in best_models.items():
    p = m.predict_proba(X_te)[:, 1]
    test_rows.append({"model": name, "kind": searches[name][0], "test_auc": roc_auc_score(y_te, p),
                      "test_pr_auc": average_precision_score(y_te, p), "brier": brier_score_loss(y_te, p)})
test_tab = pd.DataFrame(test_rows).round(4).sort_values("test_auc", ascending=False)
test_tab.to_csv(OUT / "model_comparison_test.csv", index=False)

p = final.predict_proba(X_te)[:, 1]; pred = (p >= thr).astype(int)
final_metrics = {"model": final_name, "threshold_from_oof_f1": round(thr, 3), "note": note,
                 "test_auc": roc_auc_score(y_te, p), "test_pr_auc": average_precision_score(y_te, p),
                 "brier": brier_score_loss(y_te, p), "accuracy": accuracy_score(y_te, pred),
                 "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
                 "accuracy_at_0.5": accuracy_score(y_te, p >= 0.5), "majority_class_accuracy": float(1 - y_te.mean())}
final_metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in final_metrics.items()}
(OUT / "final_test_metrics.json").write_text(json.dumps(final_metrics, indent=2))

# ------------------------------------------------ save artifacts for the app (no retraining at inference)
joblib.dump(final, ART / "model.joblib")
joblib.dump(best_models["logistic_regression"], ART / "baseline_logreg.joblib")
X_tr.assign(default=y_tr.values).to_csv(ART / "train_split.csv", index=False)
X_te.assign(default=y_te.values).to_csv(ART / "test_split.csv", index=False)
meta = {"final_model": final_name, "threshold": thr, "features": RAW_FEATURES,
        "ranges": {c: [float(X_tr[c].min()), float(X_tr[c].max())] for c in RAW_FEATURES},
        "train_means": X_tr.mean().round(4).to_dict(), "cv_summary": summary}
(ART / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))
print(comp.to_string(index=False)); print(test_tab.to_string(index=False)); print(final_metrics)
