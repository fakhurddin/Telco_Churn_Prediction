"""
Customer Churn Predictor — Streamlit app.

    streamlit run app.py
"""

import os
import sys

import altair as alt
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from predict import RISK_STYLE, feature_cols, load_model, predict_batch, predict_one  # noqa: E402

REPO_URL = "https://github.com/fakhurddin/Telco_Churn_Prediction"
PLOTS = os.path.join(ROOT, "data", "model_plots")
MAX_ROWS = 5000

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

st.markdown("""
<style>
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }
  .card { border: 1px solid #E5E7EB; border-radius: 14px; padding: 1.1rem 1.25rem; background: #FFFFFF; }
  .muted { color: #6B7280; font-size: 0.9rem; }
  .big { font-size: 2.6rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; }
  .badge { display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; }
  .bar { position: relative; height: 10px; border-radius: 999px; background: #EEF0F3; margin: 0.9rem 0 0.4rem; }
  .bar > span { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }
  .bar > i { position: absolute; top: -5px; bottom: -5px; width: 2px; background: #111827; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin: 0.5rem 0 1.25rem; }
  .stat { border: 1px solid #E5E7EB; border-radius: 12px; padding: 0.7rem 0.9rem; background: #FFFFFF; }
  .stat b { display: block; font-size: 1.5rem; line-height: 1.2; color: #111827; }
  .stat span { color: #6B7280; font-size: 0.85rem; }
  @media (max-width: 640px) { .stats { grid-template-columns: 1fr 1fr; } .big { font-size: 2.2rem; } }
  .action { padding: 0.55rem 0.8rem; border-radius: 10px; background: #F5F7FA; margin-bottom: 0.45rem; font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def model():
    return load_model()


m = model()
S = m["summary"]
T = S["test"]

EXAMPLES = {
    "High risk": dict(tenure=2, SeniorCitizen=False, gender="Female", Partner=False, Dependents=False,
                      PhoneService=True, MultipleLines=False, InternetService="Fiber optic",
                      OnlineSecurity=False, OnlineBackup=False, DeviceProtection=False, TechSupport=False,
                      StreamingTV=True, StreamingMovies=True, Contract="Month-to-month",
                      PaperlessBilling=True, PaymentMethod="Electronic check"),
    "Medium risk": dict(tenure=14, SeniorCitizen=False, gender="Male", Partner=True, Dependents=False,
                        PhoneService=True, MultipleLines=True, InternetService="DSL",
                        OnlineSecurity=False, OnlineBackup=True, DeviceProtection=False, TechSupport=False,
                        StreamingTV=False, StreamingMovies=False, Contract="Month-to-month",
                        PaperlessBilling=True, PaymentMethod="Mailed check"),
    "Low risk": dict(tenure=60, SeniorCitizen=False, gender="Male", Partner=True, Dependents=True,
                     PhoneService=True, MultipleLines=True, InternetService="DSL",
                     OnlineSecurity=True, OnlineBackup=True, DeviceProtection=True, TechSupport=True,
                     StreamingTV=False, StreamingMovies=False, Contract="Two year",
                     PaperlessBilling=False, PaymentMethod="Bank transfer (automatic)"),
}
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

if "tenure" not in st.session_state:
    st.session_state.update(EXAMPLES["Medium risk"])


def load_example(name):
    st.session_state.update(EXAMPLES[name])


def yes(v):
    return "Yes" if v else "No"


def customer_from_state():
    s = st.session_state
    internet = s.InternetService
    c = {
        "tenure": int(s.tenure), "SeniorCitizen": int(s.SeniorCitizen), "gender": s.gender,
        "Partner": yes(s.Partner), "Dependents": yes(s.Dependents),
        "PhoneService": yes(s.PhoneService),
        "MultipleLines": yes(s.MultipleLines) if s.PhoneService else "No phone service",
        "InternetService": internet, "Contract": s.Contract,
        "PaperlessBilling": yes(s.PaperlessBilling), "PaymentMethod": s.PaymentMethod,
    }
    for a in ADDONS:
        c[a] = yes(s[a]) if internet != "No" else "No internet service"
    return c


# ── header ──────────────────────────────────────────────────────────────────
st.title("Customer Churn Predictor")
st.markdown(
    "Spot telecom customers who are likely to cancel, see **why**, and get a suggested next step. "
    f"Trained on {S['train_rows'] + S['test_rows']:,} real customer records "
    "(IBM Telco Customer Churn).")
stats = [
    (f"{T['recall']:.0%}", "of leavers caught", "Share of customers who left that the model flags (test set)."),
    (f"{T['precision']:.0%}", "of flags correct", "Share of flagged customers who really left (test set)."),
    (f"{T['roc_auc']:.2f}", "ROC-AUC", "How well the model ranks leavers above stayers (1.0 = perfect)."),
    (f"{S['churn_rate']:.0%}", "average churn", "Share of all customers in the data who left."),
]
st.markdown("<div class='stats'>" + "".join(
    f"<div class='stat' title='{tip}'><b>{v}</b><span>{label}</span></div>" for v, label, tip in stats
) + "</div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Check a customer", "Score a customer list", "How good is the model?"])

# ── tab 1: single customer ──────────────────────────────────────────────────
with tab1:
    st.caption("Try an example:")
    e1, e2, e3, _ = st.columns([1, 1, 1, 3])
    e1.button("High risk", on_click=load_example, args=("High risk",), width="stretch")
    e2.button("Medium risk", on_click=load_example, args=("Medium risk",), width="stretch")
    e3.button("Low risk", on_click=load_example, args=("Low risk",), width="stretch")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Customer details")
        st.slider("Tenure (months with the company)", 1, 72, key="tenure")
        a, b = st.columns(2)
        a.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="Contract")
        b.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                                       "Credit card (automatic)"], key="PaymentMethod")
        a.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="InternetService")
        b.selectbox("Gender", ["Female", "Male"], key="gender")

        no_net = st.session_state.InternetService == "No"
        st.markdown("**Services**" + (" &nbsp;<span class='muted'>(no internet, so add-ons are off)</span>"
                                      if no_net else ""), unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        s1.toggle("Online security", key="OnlineSecurity", disabled=no_net)
        s2.toggle("Online backup", key="OnlineBackup", disabled=no_net)
        s3.toggle("Device protection", key="DeviceProtection", disabled=no_net)
        s1.toggle("Tech support", key="TechSupport", disabled=no_net)
        s2.toggle("Streaming TV", key="StreamingTV", disabled=no_net)
        s3.toggle("Streaming movies", key="StreamingMovies", disabled=no_net)

        st.markdown("**Account and household**")
        p1, p2, p3 = st.columns(3)
        p1.toggle("Phone service", key="PhoneService")
        p2.toggle("Multiple lines", key="MultipleLines", disabled=not st.session_state.PhoneService)
        p3.toggle("Paperless billing", key="PaperlessBilling")
        p1.toggle("Partner", key="Partner")
        p2.toggle("Dependents", key="Dependents")
        p3.toggle("Senior citizen", key="SeniorCitizen")

    result = predict_one(customer_from_state())
    style = RISK_STYLE[result["risk"]]
    with right:
        st.subheader("Prediction")
        pct = result["probability"] * 100
        thr = result["threshold"] * 100
        decision = ("Flagged for retention" if result["flagged"] else "Not flagged")
        st.markdown(f"""
        <div class="card">
          <div class="muted">Chance this customer cancels</div>
          <div class="big" style="color:{style['color']}">{pct:.0f}%</div>
          <span class="badge" style="background:{style['color']}1A;color:{style['color']}">{style['text']}</span>
          &nbsp;<span class="muted">{decision}</span>
          <div class="bar"><span style="width:{pct:.1f}%;background:{style['color']}"></span><i style="left:{thr:.1f}%"></i></div>
          <div class="muted">Black line = flag threshold ({thr:.0f}%). Average customer: {S['churn_rate']:.0%}.</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### What drives this prediction")
        eff = result["effects"].head(6).copy()
        eff["direction"] = eff["effect"].apply(lambda v: "Raises risk" if v > 0 else "Lowers risk")
        chart = (
            alt.Chart(eff)
            .mark_bar(cornerRadius=4)
            .encode(
                x=alt.X("effect:Q", title="Change in churn chance (percentage points)"),
                y=alt.Y("label:N", sort=list(eff["label"]), title=None,
                        axis=alt.Axis(labelLimit=220, labelFontSize=12, labelPadding=6)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                               range=["#E5484D", "#16A34A"]),
                                legend=alt.Legend(orient="bottom", title=None)),
                tooltip=[alt.Tooltip("label:N", title="Factor"),
                         alt.Tooltip("effect:Q", title="Points", format="+.1f")],
            )
            .properties(height=38 * len(eff))
        )
        st.altair_chart(chart, width="stretch", height=40 * len(eff) + 70)
        st.caption("Each bar compares this customer's value with typical customers, keeping everything else the same.")

        st.markdown("#### Suggested next step")
        for a in result["actions"]:
            st.markdown(f"<div class='action'>{a}</div>", unsafe_allow_html=True)

# ── tab 2: batch scoring ────────────────────────────────────────────────────
with tab2:
    st.subheader("Score a whole customer list")
    st.markdown(f"Upload a CSV with the columns below (up to {MAX_ROWS:,} rows). Extra columns, such as "
                "a customer ID, are kept in the result.")
    st.code(", ".join(feature_cols()), language=None, wrap_lines=True)

    raw = pd.read_csv(os.path.join(ROOT, "data", "telco_churn.csv"))
    template = raw.drop(columns=["Churn"]).sample(25, random_state=7)
    c1, c2 = st.columns([1, 1])
    c1.download_button("Download a sample CSV", template.to_csv(index=False).encode(),
                       "churn_sample_customers.csv", "text/csv", width="stretch")
    use_sample = c2.button("Score the sample list", width="stretch")
    up = st.file_uploader("Or upload your CSV", type=["csv"])

    df_in = None
    if up is not None:
        try:
            df_in = pd.read_csv(up)
        except Exception:
            st.error("Could not read that file. Please upload a comma-separated CSV.")
    elif use_sample or st.session_state.get("batch_sample"):
        st.session_state["batch_sample"] = True
        df_in = template

    if df_in is not None:
        missing = [c for c in feature_cols() if c not in df_in.columns]
        if missing:
            st.error("This file is missing: " + ", ".join(missing))
        elif len(df_in) > MAX_ROWS:
            st.error(f"Please upload at most {MAX_ROWS:,} rows (this file has {len(df_in):,}).")
        else:
            try:
                with st.spinner("Scoring customers…"):
                    scored = predict_batch(df_in)
            except ValueError as err:
                st.error(str(err))
            else:
                flagged = scored["risk"].isin(["Medium", "High"])
                k1, k2, k3 = st.columns(3)
                k1.metric("Customers scored", f"{len(scored):,}")
                k2.metric("Flagged for retention", f"{int(flagged.sum()):,}", f"{flagged.mean():.0%} of list",
                          delta_color="off")
                k3.metric("High risk", f"{int((scored['risk'] == 'High').sum()):,}")
                st.dataframe(
                    scored, hide_index=True, width="stretch", height=420,
                    column_config={
                        "churn_probability": st.column_config.ProgressColumn(
                            "Churn chance", format="percent", min_value=0.0, max_value=1.0),
                        "risk": st.column_config.TextColumn("Risk"),
                        "main_reason": st.column_config.TextColumn("Main reason"),
                    },
                )
                st.download_button("Download scored list", scored.to_csv(index=False).encode(),
                                   "scored_customers.csv", "text/csv")

# ── tab 3: model quality ────────────────────────────────────────────────────
with tab3:
    st.subheader("How good is the model?")
    st.markdown(
        f"All numbers below come from **{S['test_rows']:,} customers the model never saw** while it was being "
        "built. They were held back and used once, at the very end.")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Leavers caught (recall)", f"{T['recall']:.0%}")
    q2.metric("Flags that are right (precision)", f"{T['precision']:.0%}")
    q3.metric("ROC-AUC", f"{T['roc_auc']:.3f}")
    q4.metric("Accuracy", f"{T['accuracy']:.0%}")
    st.markdown(
        f"- The flag threshold is **{S['threshold']:.0%}**, chosen so the model catches about "
        f"**{S['target_recall']:.0%} of customers who leave**. The cost is false alarms: about half of flagged "
        f"customers would have stayed. That is a good trade when a retention offer is cheap compared with "
        f"losing a customer.\n"
        f"- Probabilities are realistic: when the model says 30%, about 30% of those customers really leave "
        f"(see the calibration chart).\n"
        f"- Accuracy is not the goal here. A model that flags nobody would also be about "
        f"{1 - S['churn_rate']:.0%} accurate, yet catch zero leavers. Recall and precision matter more.")

    g1, g2 = st.columns(2)
    for col, name, cap in [
        (g1, "02_confusion_matrix.png", "What happens to the test customers at the chosen threshold."),
        (g2, "04_calibration.png", "Predicted chance vs. what really happened."),
        (g1, "03_roc_pr_curves.png", "Ranking quality across all thresholds."),
        (g2, "05_top_drivers.png", "Which factors the model relies on most."),
    ]:
        path = os.path.join(PLOTS, name)
        if os.path.exists(path):
            col.image(path, caption=cap, width="stretch")

    with st.expander("How it was built"):
        cv = ", ".join(f"{k} {v:.3f}" for k, v in S["cv_auc"].items())
        st.markdown(
            "1. **Cleaning:** removed 11 brand-new customers with no billing history; dropped the ID column.\n"
            "2. **Features:** tenure, contract, services, billing and household details. Monthly and total "
            "charges were left out: the bill is set by the services chosen, so they added no accuracy and made "
            "explanations contradict each other.\n"
            "3. **Fair comparison:** each model is one pipeline (scaling, encoding, model) tuned with 5-fold "
            f"cross-validation on the training data only. Cross-validated ROC-AUC: {cv}.\n"
            f"4. **Chosen model:** {S['model_name']}. No synthetic oversampling, so probabilities match the real "
            f"{S['churn_rate']:.0%} churn rate.\n"
            "5. **Threshold** picked from out-of-fold predictions, then the model was tested once on the held-out "
            "set.")
        st.markdown("**Limits:** this is a public sample from one telecom company at one point in time. "
                    "Before real use it should be retrained on the company's own, recent data.")

st.divider()
st.caption(f"Built with Python, pandas, scikit-learn, Altair and Streamlit · "
           f"Data: IBM Telco Customer Churn · [Code on GitHub]({REPO_URL})")
