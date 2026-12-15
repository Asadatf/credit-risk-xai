# Testing the app

**Live app:** https://credit-xai-asadatf.streamlit.app

## What it is

The app is a credit risk review tool. You enter one credit card client's profile and six months of history, and it estimates the chance that the client misses next month's payment. It then explains why.

- **Model:** LightGBM, trained on 30,000 real Taiwanese card clients (UCI data, 2005). Test ROC-AUC is 0.781.
- **Threshold:** a client above 28.5% is flagged for review.
- **Explanations:** SHAP and LIME. Both explain the same number, the probability of default, in terms of the original 23 input fields.
- **No retraining:** the app only loads saved files from `artifacts/` and never retrains when you click.

If the page shows "This app has gone to sleep", click the button and wait about 30 seconds. Free Streamlit apps sleep after a few days without visitors.

## How the screen is laid out

- **Left panel (dark):** the client file. Three preset buttons sit at the top (Low, Late, Random), then the profile, then repayment status, bills and payments, then **Assess risk**.
- **Main sheet (light):** the result.
  - **Risk ring and verdict:** the default probability, compared with the average client (21%) and the 28.5% threshold.
  - **Why this score:** the three factors that moved the risk most, in plain sentences.
  - **How each factor moved the risk:** red bars raise the risk, blue bars lower it, in percentage points.
  - **Model check:** the technical evidence, listed below.
  - **Download assessment (JSON):** exports the current client inputs, prediction, SHAP/LIME diagnostics and agreement metrics.

## Test steps (about 5 minutes)

1. **Late preset.** Click **Late** (test client 2154, who really defaulted).
   - Expect **33%** and "Likely to miss next month's payment".
   - The top reasons are "Repayment status, Aug: 2 months late" and the low NT$30,000 limit.
2. **Low preset.** Click **Low**.
   - Expect about **4%** and a low-risk verdict.
   - Most bars should be blue.
3. **Random preset.** Click **Random** a few times. Each click loads a different real client from the held-out test set, and the verdict changes with the risk.
4. **Edit a client.**
   - Load **Late**, open *Repayment status, last 6 months*, change **Aug** to "Paid in full" and click **Assess risk**.
   - The risk should drop from 33% to about 21%.
5. **Model check panel** (scroll down). For the Late preset:
   - **SHAP:** baseline 0.2119 plus the sum of SHAP values gives 0.3312, which equals the model output. The absolute error is 0 (to machine precision), because the parts add up exactly.
   - **LIME:** local fidelity R² is 0.576 ("moderate"), the black-box prediction is 0.3312, and the surrogate prediction is 0.3946, a gap of 0.06.
   - **Agreement:** top-3 agreement is 2/3, and the 2 shared features push in the same direction.
   - Open **SHAP waterfall plot** to see the same decomposition as a chart.
   - At the bottom, **In plain words** and **Limits** give the non-technical explanation.
6. **Input checks.** Each of these should show a red error and no prediction:
   - **Credit limit** = 0
   - **Age** = 15, or Age = 110

   For a warning instead of an error, set **Credit limit** = 2,000,000. The training data maxed out at 1,000,000, so the app still predicts but warns that it is extrapolating. The payment boxes don't accept negative numbers at all.
7. **Download check.**
   - Click **Download assessment (JSON)**.
   - Open the file and verify it contains: `client.raw_features`, `prediction.default_probability`, `shap.top_5`, `lime.top_5`, and `agreement.top3_agreement`.

## Questions you should be able to answer

| Question | Short answer |
|---|---|
| Why LightGBM and not logistic regression? | +0.016 test AUC and a better Brier score (0.135 vs 0.185). It also uses raw columns, which keeps explanations in the analyst's terms. |
| Which SHAP? | The basic Shapley value from Ch20, written from scratch: average each feature's marginal contribution over orderings, with missing features filled from 100 background rows. We use 200 orderings because 23! is too many. A brute-force check over all 2^23 coalitions matches within 0.0007. |
| Why is LIME's R² only about 0.5? | The model is a sum of 264 trees, which makes it a step function, and a straight-line surrogate can't fit it closely. We tried 32 LIME settings and none passed 0.55. |
| Why do the methods disagree sometimes? | LIME fits one straight line around the client, while SHAP splits the exact prediction. For unusual clients (case 4539, a dormant card) LIME misses the pattern. |
| Does the app retrain? | No. It loads `artifacts/model.joblib` and `artifacts/explainers.joblib` once at start-up. |

The full method and results are in `report/project_report.pdf`.

## Automated checks

Steps 1, 2, 4, 5, 6 and 7 are also covered by the `pytest` suite, which GitHub Actions runs on every push and pull request.
To run it locally: `pip install -r requirements-dev.txt && pytest -v`.
