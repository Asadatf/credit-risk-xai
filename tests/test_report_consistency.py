"""The data, split and experiment records in the repository must match the numbers in the project report.

Covers report Section 1 (modeling workflow): dataset characteristics, cleaning, the 80/20 split,
the preprocessing experiments (Table 2), the hyperparameter search (Table 3), and the
cross-validation / test results (Table 4). If a record is regenerated and a number changes,
these tests fail, so the repository cannot silently drift away from the submitted report.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from common import BILL, RAW_FEATURES, TARGET

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "experiments"


def as_printed(value, printed: float) -> bool:
    """True if value shows as `printed` at the report's 3 decimals. Records keep 4 decimals, so a value such as
    0.1745 may legitimately print as 0.175: allow half a unit in the last printed place plus that rounding."""
    return abs(float(value) - printed) <= 6e-4


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(ROOT / "data" / "credit_default.csv")


@pytest.fixture(scope="module")
def train():
    return pd.read_csv(ROOT / "artifacts" / "train_split.csv")


# ------------------------------------------------------------------ 1.2 dataset characteristics
def test_dataset_size_features_and_default_rate(data):
    assert data.shape == (30_000, 24)
    assert list(data.columns) == RAW_FEATURES + [TARGET]
    assert data.isna().sum().sum() == 0
    assert as_printed(data[TARGET].mean(), 0.221)                # "22.1% of clients default"


# ------------------------------------------------------------------ 1.3 exploratory analysis and cleaning
def test_undocumented_codes_were_merged_into_other(data):
    raw = json.loads((ROOT / "results" / "eda" / "eda_summary.json").read_text())
    edu_raw = {int(k): v for k, v in raw["education_counts_raw"].items()}
    mar_raw = {int(k): v for k, v in raw["marriage_counts_raw"].items()}
    assert edu_raw[0] + edu_raw[5] + edu_raw[6] == 345            # "EDUCATION takes values 0, 5 and 6 (345 rows)"
    assert mar_raw[0] == 54                                       # "MARRIAGE takes 0 (54 rows)"
    assert set(data["EDUCATION"]) == {1, 2, 3, 4}
    assert set(data["MARRIAGE"]) == {1, 2, 3}
    assert (data["EDUCATION"] == 4).sum() == edu_raw[4] + 345
    assert (data["MARRIAGE"] == 3).sum() == mar_raw[3] + 54


def test_negative_bills_were_kept(data):
    assert (data[BILL] < 0).any(axis=1).sum() == 1_930            # "1,930 clients have a negative bill"


def test_majority_class_baseline(data):
    assert as_printed(1 - data[TARGET].mean(), 0.779)            # "always predicting no default gives 77.9%"


# ------------------------------------------------------------------ 1.4 split
def test_split_is_80_20_stratified_and_complete(data, train, test_split):
    assert len(train) == 24_000 and len(test_split) == 6_000
    assert train[TARGET].mean() == pytest.approx(data[TARGET].mean(), abs=5e-4)
    assert test_split[TARGET].mean() == pytest.approx(data[TARGET].mean(), abs=5e-4)
    # every client is in exactly one of the two splits: nothing lost, nothing duplicated
    key = lambda df: df.sort_values(list(df.columns)).reset_index(drop=True)
    pd.testing.assert_frame_equal(key(pd.concat([train, test_split])), key(data), check_dtype=False)


# ------------------------------------------------------------------ Table 2: preprocessing experiments
def test_preprocessing_experiments_table():
    fe = pd.read_csv(EXP / "feature_experiments.csv")
    assert len(fe) == 12                                          # "We then compared 12 preprocessing variants"
    best = fe.loc[fe.groupby("family")["cv_auc_mean"].idxmax()].set_index("family")
    assert as_printed(best.loc["linear", "cv_auc_mean"], 0.780)  # LR + engineered ratios, 30 features
    assert best.loc["linear", "n_features"] == 30
    assert as_printed(best.loc["tree", "cv_auc_mean"], 0.786)    # trees + engineered ratios
    raw_tree = fe.loc[fe["variant"] == "Tree: raw 23 features", "cv_auc_mean"].item()
    assert as_printed(best.loc["tree", "cv_auc_mean"] - raw_tree, 0.003)   # "Trees gained only 0.003 AUC"


def test_dropping_sex_and_marriage_costs_under_0001_auc():
    """Limitations: 'Dropping SEX and MARRIAGE cost under 0.001 CV AUC'."""
    fe = pd.read_csv(EXP / "feature_experiments.csv").set_index("variant")["cv_auc_mean"]
    assert fe["LR: ... + engineered ratios"] - fe["LR: ... drop SEX, MARRIAGE"] < 0.001
    assert fe["Tree: raw 23 features"] - fe["Tree: raw, drop SEX, MARRIAGE"] < 0.001


# ------------------------------------------------------------------ Table 3: hyperparameter search
@pytest.mark.parametrize("model,trials", [
    ("lightgbm", 40), ("xgboost", 40), ("random_forest", 25),
    ("mlp", 15), ("logistic_regression", 30), ("decision_tree", 40),
])
def test_every_tuning_trial_is_recorded(model, trials):
    assert len(pd.read_csv(EXP / f"tuning_{model}.csv")) == trials


def test_lightgbm_selected_settings():
    cv = pd.read_csv(EXP / "model_comparison_cv.csv").set_index("model")
    params = cv.loc["lightgbm", "best_params"]
    for expected in ("'n_estimators': 264", "'num_leaves': 28", "'min_child_samples': 54"):
        assert expected in params


# ------------------------------------------------------------------ Table 4 and Section 1.6/1.7: results
def test_model_was_chosen_on_cv_before_test(meta):
    cv = pd.read_csv(EXP / "model_comparison_cv.csv")
    assert cv.loc[cv["cv_auc"].idxmax(), "model"] == meta["final_model"] == "lightgbm"


def test_results_table_matches_report():
    cv = pd.read_csv(EXP / "model_comparison_cv.csv").set_index("model")
    te = pd.read_csv(EXP / "model_comparison_test.csv").set_index("model")
    report = {   # model: (CV AUC, train AUC, test AUC, test PR-AUC, Brier), as printed in Table 4
        "lightgbm": (0.787, 0.841, 0.781, 0.559, 0.135),
        "xgboost": (0.786, 0.824, 0.780, 0.558, 0.179),
        "random_forest": (0.786, 0.849, 0.776, 0.553, 0.175),
        "mlp": (0.777, 0.796, 0.769, 0.544, 0.137),
        "logistic_regression": (0.777, 0.781, 0.765, 0.532, 0.185),
        "decision_tree": (0.767, 0.775, 0.758, 0.522, 0.137),
    }
    for model, expected in report.items():
        got = (cv.loc[model, "cv_auc"], cv.loc[model, "train_auc"], te.loc[model, "test_auc"],
               te.loc[model, "test_pr_auc"], te.loc[model, "brier"])
        assert all(as_printed(g, e) for g, e in zip(got, expected)), (model, got, expected)
    assert te["test_auc"].idxmax() == "lightgbm" and te["brier"].idxmin() == "lightgbm"


def test_black_box_gain_over_baseline():
    te = pd.read_csv(EXP / "model_comparison_test.csv").set_index("model")[["test_auc", "test_pr_auc"]]
    gain = te.loc["lightgbm"] - te.loc["logistic_regression"]
    assert as_printed(gain["test_auc"], 0.016)                   # "+0.016 test AUC"
    assert as_printed(gain["test_pr_auc"], 0.027)                # "+0.027 PR-AUC"


def test_threshold_metrics_recomputed_from_saved_model(test_split, meta):
    """'At the 0.285 threshold LightGBM reaches 79.1% accuracy, 52.5% precision, 56.5% recall and an F1 of 0.545'."""
    model = joblib.load(ROOT / "artifacts" / "model.joblib")
    y = test_split[TARGET].to_numpy()
    pred = (model.predict_proba(test_split[RAW_FEATURES])[:, 1] >= meta["threshold"]).astype(int)
    assert as_printed(accuracy_score(y, pred), 0.791)
    assert as_printed(precision_score(y, pred), 0.525)
    assert as_printed(recall_score(y, pred), 0.565)
    assert as_printed(f1_score(y, pred), 0.545)
    # Limitations: "47% of flagged clients do not default"
    assert abs((1 - precision_score(y, pred)) - 0.47) < 0.005
    # and the saved record agrees with the recomputation
    saved = json.loads((EXP / "final_test_metrics.json").read_text())
    assert np.isclose(saved["f1"], f1_score(y, pred), atol=1e-4)
