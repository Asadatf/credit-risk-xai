"""Credit risk review: an explainable credit-default app (ML Project 2).

Loads the saved LightGBM model and the saved LIME/SHAP explainers (no training at request time),
takes one client's details, validates them, and shows the predicted risk with SHAP and LIME
explanations plus their diagnostics.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import BILL, CODES, LABELS, PAMT, PAY, PAY_CODES, RAW_FEATURES  # noqa: E402
from xai import agreement  # noqa: E402  (also needed to unpickle the explainers)

st.set_page_config(page_title="Credit risk review", page_icon="◐", layout="wide",
                   initial_sidebar_state="expanded")

UP, DOWN, ACCENT = "#e5484d", "#3e63dd", "#3e63dd"
MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]


# ----------------------------------------------------------------------------- artifacts
@st.cache_resource(show_spinner="Loading model and explainers…")
def load_artifacts():
    ex = joblib.load(ROOT / "artifacts" / "explainers.joblib")
    meta = json.loads((ROOT / "artifacts" / "model_meta.json").read_text())
    test = pd.read_csv(ROOT / "artifacts" / "test_split.csv")
    return ex, meta, test


ex, META, TEST = load_artifacts()
THRESHOLD = float(META["threshold"])
RANGES = META["ranges"]

# ----------------------------------------------------------------------------- styling
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, input, select, button, label {{ font-family: Geist, system-ui, sans-serif !important; }}
.stApp {{ background: #1c1d21; }}
header[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{ background: #1c1d21; border-right: 0; }}
section[data-testid="stSidebar"] * {{ color: #e8e8ea; }}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
  background: #26272c !important; border-color: #34363c !important; color: #f1f1f3 !important; border-radius: 10px !important; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] {{ background: #222327; border: 1px solid #2e3035; border-radius: 12px; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] details,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ background: transparent !important; }}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {{ background: #2a2b30 !important; }}
section[data-testid="stSidebar"] div[data-baseweb="input"], section[data-testid="stSidebar"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"], section[data-testid="stSidebar"] [data-baseweb="select"] div,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] div:has(input):not(:has(label)) {{
  background: #26272c !important; border-color: #34363c !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button {{ background: #26272c !important; color: #e8e8ea !important; }}
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button:hover {{ background: {ACCENT} !important; }}
section[data-testid="stSidebar"] svg {{ fill: #c9cad0; }}
section[data-testid="stSidebar"] .stButton button, section[data-testid="stSidebar"] .stFormSubmitButton button {{
  background: {ACCENT}; color: #fff; border: 0; border-radius: 10px; min-height: 44px; font-weight: 600; width: 100%; padding: 4px 6px; }}
section[data-testid="stSidebar"] .stButton button p {{ font-size: 13px; white-space: nowrap; }}
section[data-testid="stSidebar"] .stButton button:hover {{ filter: brightness(1.1); }}
.block-container {{ background: #fafaf9; border-radius: 18px; margin: 12px 12px 12px 0; padding: 2.2rem clamp(1rem, 3vw, 2.6rem) 2.6rem !important; max-width: none; color: #0f1013; }}
.block-container p, .block-container li, .block-container span, .block-container label, .block-container h1, .block-container h2, .block-container h3, .block-container h4 {{ color: #0f1013; }}
h1, h2, h3 {{ letter-spacing: -.02em; font-weight: 600 !important; }}
.card {{ background: #fff; border: 1px solid #ebebee; border-radius: 14px; padding: 20px 22px; height: 100%; }}
.card h4 {{ margin: 0 0 4px; font-size: 16px; font-weight: 600; }}
.sub {{ font-size: 13.5px; color: #5f6068 !important; margin: 0 0 12px; }}
.hero {{ display: grid; grid-template-columns: auto 1fr; gap: 28px; align-items: center; margin-bottom: 18px; }}
.hero h2 {{ font-size: clamp(24px, 3vw, 32px); line-height: 1.1; margin: 0 0 6px; padding: 0; }}
.hero p {{ margin: 0; color: #5f6068 !important; font-size: 16px; }}
.reason {{ display: grid; grid-template-columns: 30px 1fr; gap: 12px; padding: 9px 0; align-items: start; }}
.reason .ic {{ width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center; font-weight: 700; }}
.reason .u {{ background: #fde8e8; color: {UP} !important; }} .reason .d {{ background: #e6ebfd; color: {DOWN} !important; }}
.reason b {{ font-weight: 600; }} .reason small {{ display: block; color: #5f6068 !important; font-size: 13.5px; margin-top: 2px; }}
.bars {{ display: grid; gap: 7px; }}
.bars .r {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.2fr) 46px; gap: 10px; align-items: center; font-size: 13.5px; }}
.bars .r .v {{ color: #5f6068 !important; font-size: 12.5px; display: block; }}
.bars .t {{ height: 10px; position: relative; border-radius: 5px; background: #eeeef1; }}
.bars .t::after {{ content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px; width: 1px; background: #9a9aa3; }}
.bars .t i {{ position: absolute; top: 0; bottom: 0; border-radius: 5px; }}
.bars b {{ text-align: right; font-weight: 500; font-variant-numeric: tabular-nums; }}
.check {{ background: #eef1f8; border: 1px solid #dde3f0; border-radius: 16px; padding: 22px; margin-top: 18px; }}
.check .t {{ background: #dfe4ef; }}
.chip {{ display: inline-block; font-size: 12.5px; padding: 3px 10px; border-radius: 999px; font-weight: 600; }}
.stats {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 4px; }}
.stat {{ background: #fff; border: 1px solid #dde3f0; border-radius: 12px; padding: 12px 14px; }}
.stat b {{ display: block; font-size: 21px; font-weight: 600; font-variant-numeric: tabular-nums; }}
.stat small {{ font-size: 12.5px; color: #5f6068 !important; }}
.plain {{ font-size: 15px; color: #3f4048 !important; border-top: 1px solid #ebebee; padding-top: 16px; margin-top: 18px; max-width: 80ch; }}
.warn {{ background: #fff6e5; border: 1px solid #f3d9a4; border-radius: 10px; padding: 10px 14px; font-size: 14px; margin-bottom: 14px; }}
@media (max-width: 700px) {{ .hero {{ grid-template-columns: 1fr; }} .block-container {{ margin: 0; border-radius: 0; }}
  .bars .r {{ grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 46px; }} }}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- input
def preset(name: str) -> dict:
    if name == "Low-risk example":
        x = {"LIMIT_BAL": 360000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 41,
             **{p: -1 for p in PAY}, **dict(zip(BILL, [12450, 9870, 15320, 8840, 11200, 7600])),
             **dict(zip(PAMT, [9870, 15320, 8840, 11200, 7600, 12000]))}
        return x
    if name == "Late payer example":
        return TEST.loc[2154, RAW_FEATURES].to_dict()
    return {}


def random_client() -> dict:
    return TEST.sample(1).iloc[0][RAW_FEATURES].to_dict()


if "client" not in st.session_state:
    st.session_state.client = preset("Late payer example")
    st.session_state.source = "Late payer example (test client 2154)"


def set_client(values: dict, source: str):
    st.session_state.client = {k: int(v) for k, v in values.items()}
    st.session_state.source = source
    for k in RAW_FEATURES:                       # reset widget state so the form shows the new values
        st.session_state.pop(f"in_{k}", None)


with st.sidebar:
    st.markdown("### Client file")
    c1, c2, c3 = st.columns(3)
    if c1.button("Low", use_container_width=True, help="Low-risk example"):
        set_client(preset("Low-risk example"), "Low-risk example (illustrative)")
    if c2.button("Late", use_container_width=True, help="Late payer example"):
        set_client(preset("Late payer example"), "Late payer example (test client 2154)")
    if c3.button("Random", use_container_width=True):
        r = random_client(); set_client(r, "Random client from the held-out test set")
    st.caption(f"Loaded: {st.session_state.source}")

    cl = st.session_state.client
    with st.form("client_form", border=False):
        st.markdown("**Profile**")
        limit = st.number_input(LABELS["LIMIT_BAL"], min_value=0, step=10000, value=int(cl["LIMIT_BAL"]), key="in_LIMIT_BAL")
        age = st.number_input(LABELS["AGE"], min_value=0, max_value=120, step=1, value=int(cl["AGE"]), key="in_AGE")
        sex = st.selectbox(LABELS["SEX"], list(CODES["SEX"]), index=list(CODES["SEX"]).index(int(cl["SEX"])),
                           format_func=CODES["SEX"].get, key="in_SEX")
        edu = st.selectbox(LABELS["EDUCATION"], list(CODES["EDUCATION"]), index=list(CODES["EDUCATION"]).index(int(cl["EDUCATION"])),
                           format_func=CODES["EDUCATION"].get, key="in_EDUCATION")
        mar = st.selectbox(LABELS["MARRIAGE"], list(CODES["MARRIAGE"]), index=list(CODES["MARRIAGE"]).index(int(cl["MARRIAGE"])),
                           format_func=CODES["MARRIAGE"].get, key="in_MARRIAGE")
        pay_opts = list(range(-2, 9))
        vals = {}
        with st.expander("Repayment status, last 6 months", expanded=True):
            for p, m in zip(PAY, MONTHS):
                vals[p] = st.selectbox(m, pay_opts, index=pay_opts.index(int(cl[p])), format_func=PAY_CODES.get, key=f"in_{p}")
        with st.expander("Bill amounts (NT$)"):
            for b, m in zip(BILL, MONTHS):
                vals[b] = st.number_input(m, step=1000, value=int(cl[b]), key=f"in_{b}")
        with st.expander("Amounts paid (NT$)"):
            for a, m in zip(PAMT, MONTHS):
                vals[a] = st.number_input(m, min_value=0, step=1000, value=int(cl[a]), key=f"in_{a}")
        submitted = st.form_submit_button("Assess risk")
    if submitted:
        st.session_state.client = {"LIMIT_BAL": limit, "SEX": sex, "EDUCATION": edu, "MARRIAGE": mar, "AGE": age, **vals}
        st.session_state.source = "Entered by hand"
    st.caption("Data: UCI Default of Credit Card Clients (Taiwan, 2005). Model: LightGBM, test ROC-AUC 0.781.")


# ----------------------------------------------------------------------------- validation
def validate(c: dict):
    errors, warnings = [], []
    if c["LIMIT_BAL"] <= 0:
        errors.append("Credit limit must be greater than 0.")
    if not 18 <= c["AGE"] <= 100:
        errors.append("Age must be between 18 and 100.")
    if any(c[a] < 0 for a in PAMT):
        errors.append("Amounts paid can't be negative.")
    for k in ["LIMIT_BAL", "AGE"] + BILL + PAMT:
        lo, hi = RANGES[k]
        if not lo <= c[k] <= hi:
            warnings.append(f"{LABELS[k]} = {c[k]:,} is outside the range seen in training ({lo:,.0f} to {hi:,.0f}); "
                            "the prediction there is an extrapolation.")
    return errors, warnings


client = st.session_state.client
errors, warnings = validate(client)
if errors:
    st.error("Please fix the client file: " + " ".join(errors))
    st.stop()

x = pd.DataFrame([client])[RAW_FEATURES].astype(float)


# ----------------------------------------------------------------------------- explain (cached per client)
@st.cache_data(show_spinner="Explaining…", max_entries=256)
def explain(row: tuple):
    xx = pd.DataFrame([row], columns=RAW_FEATURES).astype(float)
    s = ex.shap_explain(xx)
    l = ex.lime_explain(xx, seed=0)
    a = agreement(l["contrib"], s["phi"])
    return s, l, a


S, L, A = explain(tuple(x.iloc[0].tolist()))
p = S["p_default"]; base = S["base_value"]


# ----------------------------------------------------------------------------- helpers
def nice_value(f, v):
    v = int(v)
    if f in PAY:
        return PAY_CODES[v]
    if f in CODES:
        return CODES[f][v]
    if f == "AGE":
        return f"{v}"
    return f"NT$ {v:,}"


def bars(series: pd.Series, k: int = 8, show_value=True, scale=100, unit="pts"):
    top = series.reindex(series.abs().sort_values(ascending=False).index).head(k)
    mx = max(top.abs().max(), 1e-9)
    rows = []
    for f, v in top.items():
        w = abs(v) / mx * 50
        left = 50 - w if v < 0 else 50
        val = f'<span class="v">{nice_value(f, client[f])}</span>' if show_value else ""
        rows.append(f'<div class="r"><span>{LABELS[f]}{val}</span><div class="t"><i style="left:{left}%;width:{w}%;'
                    f'background:{UP if v >= 0 else DOWN}"></i></div><b>{"+" if v >= 0 else "−"}{abs(v) * scale:.1f}</b></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


def ring(prob: float):
    r, c = 56, 2 * np.pi * 56
    col = UP if prob >= THRESHOLD else DOWN
    return (f'<svg width="132" height="132" viewBox="0 0 132 132" role="img" aria-label="{prob:.0%} risk">'
            f'<circle cx="66" cy="66" r="{r}" fill="none" stroke="#ececef" stroke-width="12"/>'
            f'<circle cx="66" cy="66" r="{r}" fill="none" stroke="{col}" stroke-width="12" stroke-linecap="round" '
            f'stroke-dasharray="{c * prob:.1f} 999" transform="rotate(-90 66 66)"/>'
            f'<text x="66" y="73" text-anchor="middle" font-family="Geist" font-size="30" font-weight="600" fill="#0f1013">{prob:.0%}</text></svg>')


def reasons(phi: pd.Series):
    """Plain-language reasons from SHAP: the 3 biggest pushes, grouped into up / down."""
    top = phi.reindex(phi.abs().sort_values(ascending=False).index).head(3)
    out = []
    for f, v in top.items():
        d = "raises" if v > 0 else "lowers"
        cls, ic = ("u", "↑") if v > 0 else ("d", "↓")
        out.append(f'<div class="reason"><span class="ic {cls}">{ic}</span><div><b>{LABELS[f]}: {nice_value(f, client[f])}</b>'
                   f'<small>{d.capitalize()} the risk by about {abs(v) * 100:.1f} percentage points compared with an average client.</small></div></div>')
    return "".join(out)


def fidelity_band(r2):
    if r2 > 0.9: return "excellent", "#18794e", "#e6f6ec"
    if r2 > 0.7: return "good", "#18794e", "#e6f6ec"
    if r2 > 0.5: return "moderate", "#8a5a00", "#fff1d6"
    return "poor", "#b42318", "#fde8e8"


def build_assessment_report(c: dict, shap_res: dict, lime_res: dict, agree: dict) -> dict:
    top_shap = shap_res["phi"].abs().sort_values(ascending=False).index[:5]
    top_lime = lime_res["contrib"].abs().sort_values(ascending=False).index[:5]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "client": {
            "raw_features": {f: int(c[f]) for f in RAW_FEATURES},
            "display_values": {LABELS[f]: nice_value(f, c[f]) for f in RAW_FEATURES},
        },
        "prediction": {
            "default_probability": float(shap_res["p_default"]),
            "baseline_probability": float(shap_res["base_value"]),
            "threshold": float(THRESHOLD),
            "review_flag": bool(shap_res["p_default"] >= THRESHOLD),
        },
        "shap": {
            "reconstructed": float(shap_res["reconstructed"]),
            "model_output": float(shap_res["model_output"]),
            "abs_error": float(shap_res["abs_error"]),
            "top_5": [
                {"feature": f, "label": LABELS[f], "contribution_probability_points": float(shap_res["phi"][f])}
                for f in top_shap
            ],
        },
        "lime": {
            "fidelity_r2": float(lime_res["fidelity_r2"]),
            "blackbox_pred": float(lime_res["blackbox_pred"]),
            "surrogate_pred": float(lime_res["surrogate_pred"]),
            "surrogate_gap": float(abs(lime_res["surrogate_pred"] - lime_res["blackbox_pred"])),
            "top_5": [
                {"feature": f, "label": LABELS[f], "contribution_probability_points": float(lime_res["contrib"][f])}
                for f in top_lime
            ],
        },
        "agreement": {
            "top3_agreement": float(agree["topk_agreement"]),
            "directional_agreement": (None if pd.isna(agree["directional_agreement"])
                                      else float(agree["directional_agreement"])),
            "shared_top_features": list(agree["shared"]),
        },
    }


# ----------------------------------------------------------------------------- page
for w in warnings:
    st.markdown(f'<div class="warn">⚠ {w}</div>', unsafe_allow_html=True)

flag = p >= THRESHOLD
headline = "Likely to miss next month's payment" if flag else "Unlikely to miss next month's payment"
st.markdown(f'''<div class="hero">{ring(p)}<div><h2>{headline}</h2>
<p>{p:.0%} chance of default, against {base:.0%} for an average client. {"Above" if flag else "Below"} the {THRESHOLD:.1%} review threshold.</p></div></div>''',
            unsafe_allow_html=True)

c1, c2 = st.columns(2, gap="medium")
c1.markdown(f'<div class="card"><h4>Why this score</h4><p class="sub">The three factors that moved this client\'s risk the most.</p>{reasons(S["phi"])}</div>',
            unsafe_allow_html=True)
c2.markdown(f'<div class="card"><h4>How each factor moved the risk</h4><p class="sub">Percentage points, from the average client ({base:.1%}) '
            f'to this client ({p:.1%}). Red raises risk, blue lowers it.</p>{bars(S["phi"], 8)}</div>', unsafe_allow_html=True)

# ---------------- Model check (technical layer)
band, bcol, bbg = fidelity_band(L["fidelity_r2"])
agree_ok = A["topk_agreement"] >= 2 / 3 and band in ("good", "excellent")
status = ("Explanations agree and LIME fits well" if agree_ok else
          "SHAP is exact; LIME is only a rough cross-check here" if band in ("moderate", "poor") else
          "Methods rank factors differently")
st.markdown(f'''<div class="check"><div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center">
<h3 style="margin:0;font-size:20px">Model check</h3><span class="chip" style="background:{ACCENT};color:#fff">{status}</span></div>
<p class="sub" style="margin-top:6px">Both methods explain the same number: the model's <b>probability of default</b> (scale 0 to 1, shown here in percentage points).</p></div>''',
            unsafe_allow_html=True)

m1, m2 = st.columns(2, gap="medium")
with m1:
    st.markdown(f'''<div class="card"><h4>SHAP (basic Shapley values)</h4>
<p class="sub">Each feature's fair share of the gap between this client and the average of 100 background clients: its marginal contribution, averaged over 200 orderings of the features.</p>
{bars(S["phi"], 6, show_value=False)}
<div class="stats" style="margin-top:14px">
<div class="stat"><b>{base:.4f}</b><small>baseline E[f(X)]</small></div>
<div class="stat"><b>{S["reconstructed"]:.4f}</b><small>baseline + Σ SHAP</small></div>
<div class="stat"><b>{S["model_output"]:.4f}</b><small>model output</small></div>
<div class="stat"><b>{S["abs_error"]:.1e}</b><small>absolute reconstruction error</small></div></div></div>''', unsafe_allow_html=True)
with m2:
    st.markdown(f'''<div class="card"><h4>LIME (local linear surrogate)</h4>
<p class="sub">A weighted linear model fitted to 5,000 variations around this client. Bars: slope × distance from the average client.</p>
{bars(L["contrib"], 6, show_value=False)}
<div class="stats" style="margin-top:14px">
<div class="stat"><b>{L["fidelity_r2"]:.3f}</b><small>local fidelity R² · <span class="chip" style="background:{bbg};color:{bcol}">{band}</span></small></div>
<div class="stat"><b>{L["blackbox_pred"]:.4f}</b><small>black-box prediction</small></div>
<div class="stat"><b>{L["surrogate_pred"]:.4f}</b><small>surrogate prediction</small></div>
<div class="stat"><b>{abs(L["surrogate_pred"] - L["blackbox_pred"]):.4f}</b><small>surrogate gap</small></div></div></div>''', unsafe_allow_html=True)

shared = A["shared"]
dir_txt = "n/a (no shared features)" if not shared else f'{int(round(A["directional_agreement"] * len(shared)))} of {len(shared)} shared push the same way'
st.markdown(f'''<div class="card" style="margin-top:16px"><h4>Do the two methods agree?</h4>
<div class="stats" style="margin-top:10px">
<div class="stat"><b>{len(shared)}/3</b><small>top-3 agreement = {A["topk_agreement"]:.2f}</small></div>
<div class="stat"><b>{dir_txt.split(" ")[0] if shared else "–"}</b><small>directional agreement: {dir_txt}</small></div>
<div class="stat"><b style="font-size:15px">{" · ".join(LABELS[f] for f in A["top_shap"])}</b><small>SHAP top 3</small></div>
<div class="stat"><b style="font-size:15px">{" · ".join(LABELS[f] for f in A["top_lime"])}</b><small>LIME top 3</small></div></div>
<p class="sub" style="margin-top:12px">Ranked by absolute importance; shared features count once. Both use the original input fields, so the lists are directly comparable.</p></div>''',
            unsafe_allow_html=True)

report = build_assessment_report(client, S, L, A)
st.download_button(
    "Download assessment (JSON)",
    data=json.dumps(report, indent=2),
    file_name=f"credit-risk-assessment-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json",
    mime="application/json",
    use_container_width=True,
)

@st.cache_resource
def _plot_lock():
    import threading
    return threading.Lock()


@st.cache_data(max_entries=256, show_spinner=False)
def waterfall_png(phi: tuple, base_value: float, data: tuple) -> bytes:
    """Draw the SHAP waterfall to PNG bytes. pyplot keeps global state, and Streamlit serves
    each visitor in its own thread, so drawing happens under a lock on a fresh figure."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    with _plot_lock():
        plt.close("all")
        plt.figure(figsize=(8, 5))
        expl = shap.Explanation(values=np.array(phi), base_values=base_value, data=np.array(data),
                                feature_names=[LABELS[f] for f in RAW_FEATURES])
        shap.plots.waterfall(expl, max_display=10, show=False)
        fig = plt.gcf()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    return buf.getvalue()


with st.expander("SHAP waterfall plot"):
    st.image(waterfall_png(tuple(map(float, S["phi"].values)), float(base),
                           tuple(map(float, x.iloc[0].values))), width="stretch")

top_reason = LABELS[A["top_shap"][0]].lower()
st.markdown(f'''<div class="plain"><b>In plain words.</b> The model estimates a {p:.0%} chance that this client misses next month's payment,
compared with {base:.0%} for a typical client. The biggest single reason is the client's {top_reason}. The bars show how much each fact moved the
estimate up or down.<br><br><b>Limits.</b> These are the model's reasons, learned from Taiwanese card data from 2005, not proof of cause: changing
one fact won't necessarily change the outcome by the amount shown. The explanations describe this one client only. LIME is an approximation; its fit
for this client is {band} (R² = {L["fidelity_r2"]:.2f}), so trust its ranking less when the fit is moderate or poor. SHAP adds up exactly but depends
on which clients count as "average". Sex and marital status are model inputs and appear in explanations; they should not be used to justify a decision.</div>''',
            unsafe_allow_html=True)
