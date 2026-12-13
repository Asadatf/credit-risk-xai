"""Step 2 - Preprocessing / feature-set experiments (training split only, 5-fold CV).

Question: which preprocessing choices actually help?  We try them, we don't guess.
  * one-hot vs integer codes for SEX / EDUCATION / MARRIAGE / PAY_x
  * signed-log transform of the money columns (skew fix) for the linear model
  * engineered ratio features (utilisation, payment ratio, months late ...)
  * dropping columns: demographics (SEX, MARRIAGE), collinear older bills (BILL_AMT2-6)
Each variant is scored with the SAME folds for a linear model and a fast tree model.
"""
import json
import time

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common import BILL, CAT, PAMT, PAY, RES, SEED, engineer, load, slog

OUT = RES / "experiments"; OUT.mkdir(parents=True, exist_ok=True)
X, y = load()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def linear(onehot_cols, log_cols):
    def build(cols):
        num = [c for c in cols if c not in onehot_cols]
        lg = [c for c in num if c in log_cols]; plain = [c for c in num if c not in log_cols]
        tr = [("oh", OneHotEncoder(handle_unknown="ignore"), [c for c in onehot_cols if c in cols]),
              ("plain", StandardScaler(), plain)]
        if lg:
            tr.append(("log", Pipeline([("slog", FunctionTransformer(slog)), ("sc", StandardScaler())]), lg))
        return Pipeline([("prep", ColumnTransformer(tr)),
                         ("lr", LogisticRegression(C=1.0, max_iter=3000))])
    return build


def tree():
    return lambda cols: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                       random_state=SEED, verbose=-1)


MONEY = ["LIMIT_BAL"] + BILL + PAMT
ENG = ["UTIL_1", "AVG_UTIL", "PAY_RATIO_1", "TOTAL_PAID_6M", "BILL_TREND"]
variants = [
    # name, model family, builder, use engineered?, columns to drop
    ("LR: integer codes, raw scale", "linear", linear([], []), False, []),
    ("LR: one-hot SEX/EDU/MARRIAGE", "linear", linear(CAT, []), False, []),
    ("LR: one-hot cats + PAY_x", "linear", linear(CAT + PAY, []), False, []),
    ("LR: one-hot cats + PAY_x + signed-log money", "linear", linear(CAT + PAY, MONEY), False, []),
    ("LR: ... + engineered ratios", "linear", linear(CAT + PAY, MONEY + ENG), True, []),
    ("LR: ... drop SEX, MARRIAGE", "linear", linear(["EDUCATION"] + PAY, MONEY + ENG), True, ["SEX", "MARRIAGE"]),
    ("LR: ... drop BILL_AMT2-6", "linear", linear(CAT + PAY, MONEY + ENG), True, BILL[1:]),
    ("Tree: raw 23 features", "tree", tree(), False, []),
    ("Tree: + engineered ratios", "tree", tree(), True, []),
    ("Tree: raw, drop SEX, MARRIAGE", "tree", tree(), False, ["SEX", "MARRIAGE"]),
    ("Tree: raw, drop BILL_AMT2-6", "tree", tree(), False, BILL[1:]),
    ("Tree: raw, drop all BILL_AMT", "tree", tree(), False, BILL),
]

rows = []
for name, fam, build, eng, drop in variants:
    Xv = engineer(X_tr) if eng else X_tr
    Xv = Xv.drop(columns=drop)
    t = time.time()
    s = cross_val_score(build(list(Xv.columns)), Xv, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
    rows.append({"variant": name, "family": fam, "n_features": Xv.shape[1],
                 "cv_auc_mean": round(s.mean(), 4), "cv_auc_std": round(s.std(), 4),
                 "seconds": round(time.time() - t, 1)})
    print(rows[-1], flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT / "feature_experiments.csv", index=False)
print(res.to_string(index=False))
