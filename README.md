# Credit risk review: an explainable credit-default app

ML course, Project 2: build and deploy an explainable ML application.

Given one credit-card client's last six months of history, the app predicts the probability that the client
**defaults on next month's payment**. It explains that prediction two ways, with **SHAP** (the basic Shapley value from course Ch20) and **LIME**,
and shows diagnostics for both: LIME fidelity R², SHAP baseline, reconstruction and error, and top-3 and directional
agreement between the two. The app can also export each assessment (inputs, prediction, SHAP/LIME diagnostics and agreement)
as a JSON file for review or audit trails.

- **Live app:** https://credit-xai-asadatf.streamlit.app (how to test it: [TESTING.md](TESTING.md))
- **Report:** [report/project_report.pdf](report/project_report.pdf) (LaTeX source in `report/latex/`)
- **Data:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
  (Yeh & Lien, 2009). 30,000 clients, 23 input features, 22.1% defaults.
- **Final model:** LightGBM. Test ROC-AUC 0.781, PR-AUC 0.559, Brier 0.135; decision threshold 0.285 (chosen on out-of-fold training predictions).

## Repository layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit app. Loads saved artifacts only and never retrains. |
| `src/common.py` | Feature names, labels and code meanings shared by every script. |
| `src/xai.py` | LIME + SHAP pipeline and the agreement metric (used by the app and the evaluation). |
| `src/s01_eda.py` | Load, clean and explore the data → `data/credit_default.csv`, `results/eda/` |
| `src/s02_feature_experiments.py` | Preprocessing experiments (encoding, log transform, engineered features, column drops) → `results/experiments/feature_experiments.csv` |
| `src/s03_tune_models.py` | Tune logistic regression, decision tree, random forest, XGBoost, LightGBM and MLP; choose the model; test once; save artifacts → `results/experiments/`, `artifacts/` |
| `src/s04_evaluate_explanations.py` | LIME/SHAP diagnostics on 30 random test clients, representative cases, 5-seed stability → `results/explanations/` |
| `src/s05_lime_settings.py` | LIME settings study (scale, kernel width, discretisation, categorical repayment status) → `results/explanations/lime_settings_*.csv` |
| `src/s06_save_explainers.py` | Builds the explainers once and saves `artifacts/explainers.joblib` |
| `src/app_logic.py` | The app's Streamlit-free logic (input validation, value formatting, JSON export), moved out of `app.py` so it can be unit-tested |
| `tests/` | `pytest` suite that checks the data, split and experiment records against the numbers in the report, and the app's logic and saved model against TESTING.md |
| `.github/workflows/tests.yml` | CI: runs the test suite on every push and pull request |
| `artifacts/` | `model.joblib`, `explainers.joblib`, `model_meta.json` (threshold, ranges, CV summary), train/test splits |
| `results/` | Every experiment record: EDA tables, every tuning trial, model comparisons, explanation evaluation |

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. get the data (about 5.5 MB)
mkdir -p data/raw_download && cd data/raw_download
curl -L -o credit.zip "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip" && unzip credit.zip && cd ../..

# 2. run the pipeline in order (about 20 minutes on a laptop; tuning is most of it)
cd src
python s01_eda.py
python s02_feature_experiments.py
python s03_tune_models.py
python s04_evaluate_explanations.py
python s05_lime_settings.py
python s06_save_explainers.py
cd ..

# 3. run the app
streamlit run app.py
```

Every random step uses a fixed seed (split and CV: 42; LIME: 0; 30-row sample: 2026).

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

The tests need only the files already in the repository (no data download, no retraining). They check that the
repository still matches the report:

- **Data and cleaning** (`tests/test_report_consistency.py`): 30,000 clients, 22.1% defaults, no missing values, undocumented
  EDUCATION and MARRIAGE codes merged into 'other', negative bills kept, and an 80/20 stratified split that holds every client exactly once.
- **Experiment records**: the 12 preprocessing variants (Table 2), the number of tuning trials per model (Table 3), the CV and
  test results (Table 4), and the accuracy, precision, recall and F1 at the 0.285 threshold, recomputed from the saved model.
- **App logic** (`tests/test_app_logic.py`): the input rules from TESTING.md step 6, formatting of coded values, and the JSON export.
- **Saved artifacts** (`tests/test_artifacts.py`): test ROC-AUC 0.781, and the Late, Low and edited-Late presets from TESTING.md.
  A dependency upgrade that silently changes predictions makes these fail.

GitHub Actions runs the same suite on every push and pull request (`.github/workflows/tests.yml`).

## Method notes

- **No leakage:** an 80/20 stratified split comes first. Every scaler and encoder sits inside a scikit-learn `Pipeline`, so it is
  fitted only on training folds. The decision threshold is chosen on out-of-fold training predictions. The test split is scored once.
- **SHAP:** the basic Shapley value of course Ch20 (Sections 2.2 to 2.4), implemented from scratch in `src/xai.py` (`basic_shapley`),
  with no shap explainer. v(S) is the average model output with the features in S taken from the client and the rest filled from
  100 background training clients. Each feature's value is its marginal contribution averaged over orderings of the features.
  23 features have 23! orderings, so we average over 200 seeded orderings (100 random ones plus their reverses). Local accuracy
  (baseline + ΣSHAP = prediction) holds exactly. `src/s07_exact_shapley_check.py` enumerates all 2^23 coalitions for one client:
  the sampled values are within 0.0007 of the exact ones. Values are on the probability scale, the same output LIME explains.
  The `shap` package is used only to draw the waterfall plot.
- **LIME:** `LimeTabularExplainer` in regression mode on P(default), with continuous features sampled around the client,
  the default kernel width 0.75·√23, 5,000 samples and seed 0. Importance = slope × standardised distance from the training mean.
- **Agreement:** rank features by |importance| in each method, count the shared features in the two top-3 lists and divide by 3.
  Directional agreement is the share of those shared features with the same sign.

## Deploy (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. On share.streamlit.io choose **New app**, pick the repository, set the main file to `app.py` and Python to 3.12, then deploy.

The app needs only `app.py`, `src/`, `artifacts/`, `requirements.txt` and `.streamlit/`.

## Known issue

On macOS with Anaconda's Python, XGBoost 3.x fails to load (`symbol ___kmpc_dispatch_deinit not found`) because
Anaconda's `libomp` is too old. We pinned XGBoost 2.1.4. The app itself uses only LightGBM.
