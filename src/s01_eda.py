"""Step 1 - Load, clean and explore the UCI 'Default of Credit Card Clients' data.

Writes:
  data/credit_default.csv          cleaned data (one row per client)
  results/eda/*.csv, *.png         EDA tables and figures
  results/eda/eda_summary.json     the numbers the learning guide quotes
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_download" / "default of credit card clients.xls"
OUT = ROOT / "results" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- load
df = pd.read_excel(RAW, header=1)
summary = {"raw_shape": list(df.shape), "raw_columns": list(df.columns)}

df = df.rename(columns={"default payment next month": "default", "PAY_0": "PAY_1"})
summary["duplicate_ids"] = int(df["ID"].duplicated().sum())
df = df.drop(columns=["ID"])                      # ID carries no information
summary["exact_duplicate_rows"] = int(df.duplicated().sum())
summary["missing_values"] = int(df.isna().sum().sum())

# ---------------------------------------------------------------- data quality
# EDUCATION documented as 1=grad school, 2=university, 3=high school, 4=others
# but the file also has 0, 5, 6 (undocumented).  MARRIAGE: 1,2,3 documented, 0 is not.
summary["education_counts_raw"] = df["EDUCATION"].value_counts().sort_index().to_dict()
summary["marriage_counts_raw"] = df["MARRIAGE"].value_counts().sort_index().to_dict()
pay_cols = [f"PAY_{i}" for i in range(1, 7)]
summary["pay_values_raw"] = sorted(pd.unique(df[pay_cols].values.ravel()).tolist())
bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
summary["negative_bill_rows"] = int((df[bill_cols] < 0).any(axis=1).sum())

def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Row-wise fixes only (no statistics learned from data -> no leakage)."""
    d = d.copy()
    d["EDUCATION"] = d["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # undocumented -> 'others'
    d["MARRIAGE"] = d["MARRIAGE"].replace({0: 3})                 # undocumented -> 'others'
    return d

df = clean(df)
df.to_csv(ROOT / "data" / "credit_default.csv", index=False)
summary["clean_shape"] = list(df.shape)
summary["n_features"] = df.shape[1] - 1
summary["default_rate"] = round(float(df["default"].mean()), 4)

# ---------------------------------------------------------------- univariate
desc = df.describe().T
desc["skew"] = df.skew()
desc.round(3).to_csv(OUT / "describe.csv")
summary["most_skewed"] = desc["skew"].abs().sort_values(ascending=False).head(6).round(2).to_dict()

# ---------------------------------------------------------------- target relationships
rows = []
y = df["default"]
for c in df.columns.drop("default"):
    x = df[c]
    if x.nunique() <= 11:               # categorical / ordinal: chi-square test
        tab = pd.crosstab(x, y)
        chi2, p, _, _ = stats.chi2_contingency(tab)
        n = tab.values.sum(); k = min(tab.shape) - 1
        cramer = np.sqrt(chi2 / (n * k)) if k else 0
        rows.append({"feature": c, "test": "chi2", "stat": chi2, "p": p, "effect": cramer, "effect_name": "Cramer V"})
    else:                               # numeric: point-biserial + Mann-Whitney
        r, p = stats.pointbiserialr(y, x)
        rows.append({"feature": c, "test": "point-biserial", "stat": r, "p": p, "effect": abs(r), "effect_name": "|r|"})
assoc = pd.DataFrame(rows).sort_values("effect", ascending=False)
assoc.round(5).to_csv(OUT / "target_association.csv", index=False)
summary["target_association_top10"] = assoc.head(10)[["feature", "effect_name", "effect"]].round(3).to_dict("records")
summary["target_association_bottom5"] = assoc.tail(5)[["feature", "effect_name", "effect", "p"]].round(4).to_dict("records")

# default rate by category
for c in ["SEX", "EDUCATION", "MARRIAGE", "PAY_1"]:
    summary[f"default_rate_by_{c}"] = df.groupby(c)["default"].agg(["mean", "size"]).round(3).reset_index().to_dict("records")

# ---------------------------------------------------------------- multicollinearity
corr = df.drop(columns="default").corr()
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
         .rename("r").reset_index().assign(absr=lambda t: t.r.abs())
         .sort_values("absr", ascending=False))
pairs.head(20).round(3).to_csv(OUT / "top_correlated_pairs.csv", index=False)
summary["top_correlated_pairs"] = pairs.head(8)[["level_0", "level_1", "r"]].round(3).values.tolist()

# ---------------------------------------------------------------- figures
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(df.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(df.shape[1]), df.columns, rotation=90, fontsize=7)
ax.set_yticks(range(df.shape[1]), df.columns, fontsize=7)
fig.colorbar(im); ax.set_title("Correlation matrix"); fig.tight_layout()
fig.savefig(OUT / "corr_heatmap.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
r = df.groupby("PAY_1")["default"].mean()
ax.bar(r.index.astype(str), r.values, color="#c8371e")
ax.set_xlabel("PAY_1 (repayment status last month: -2/-1/0 = paid, 1..8 = months late)")
ax.set_ylabel("default rate"); fig.tight_layout()
fig.savefig(OUT / "default_rate_by_pay1.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
axes[0].hist(df["LIMIT_BAL"], bins=60, color="#555"); axes[0].set_title("LIMIT_BAL (raw)")
axes[1].hist(np.log1p(df["LIMIT_BAL"]), bins=60, color="#555"); axes[1].set_title("log1p(LIMIT_BAL)")
fig.tight_layout(); fig.savefig(OUT / "limit_bal_skew.png"); plt.close(fig)

(OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
