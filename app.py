"""
Customer Churn Predictor: the Streamlit app.

    streamlit run app.py
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from config import AMBER, BLUE, CATEGORICAL_COLS, FEATURES, GREEN, LABELS, MUTED, PLOT_DIR, RAW_PATH, RED, TARGET  # noqa: E402
from predict import load_model, predict_batch, predict_one  # noqa: E402

REPO_URL = "https://github.com/fakhurddin/Telco_Churn_Prediction"
MAX_ROWS = 5000

# Colour, soft background and plain-language meaning of each risk level
RISK = {
    "Low": {"color": GREEN, "bg": "#F0FDF4", "text": "Low risk", "meaning": "Unlikely to leave."},
    "Medium": {"color": AMBER, "bg": "#FFFBEB", "text": "Medium risk", "meaning": "Worth a retention check-in."},
    "High": {"color": RED, "bg": "#FEF2F2", "text": "High risk", "meaning": "Act soon: likely to leave."},
}

# Form choices -> model columns
ADDONS = {"Online security": "OnlineSecurity", "Online backup": "OnlineBackup",
          "Device protection": "DeviceProtection", "Tech support": "TechSupport",
          "Streaming TV": "StreamingTV", "Streaming movies": "StreamingMovies"}
HOUSEHOLD = {"Senior citizen": "SeniorCitizen", "Partner": "Partner", "Dependents": "Dependents"}
CONTRACTS = ["Month-to-month", "One year", "Two year"]
INTERNET = ["Fiber optic", "DSL", "No"]
PAYMENTS = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]

EXAMPLES = {
    "High risk": dict(tenure=2, Contract="Month-to-month", PaymentMethod="Electronic check", PaperlessBilling=True,
                      InternetService="Fiber optic", PhoneService=True, MultipleLines=False,
                      addons=["Streaming TV", "Streaming movies"], household=[], gender="Female"),
    "Medium risk": dict(tenure=14, Contract="Month-to-month", PaymentMethod="Mailed check", PaperlessBilling=True,
                        InternetService="DSL", PhoneService=True, MultipleLines=True,
                        addons=["Online backup"], household=["Partner"], gender="Male"),
    "Low risk": dict(tenure=60, Contract="Two year", PaymentMethod="Bank transfer (automatic)", PaperlessBilling=False,
                     InternetService="DSL", PhoneService=True, MultipleLines=True,
                     addons=["Online security", "Online backup", "Device protection", "Tech support"],
                     household=["Partner", "Dependents"], gender="Male"),
}

# What each column of an uploaded list means (allowed values come from the data)
MEANING = {
    "tenure": "Months with the company", "SeniorCitizen": "1 = senior citizen, 0 = not",
    "gender": "Customer's gender", "Partner": "Has a partner", "Dependents": "Has dependents",
    "PhoneService": "Has phone service", "MultipleLines": "Has more than one phone line",
    "InternetService": "Type of internet", "OnlineSecurity": "Add-on", "OnlineBackup": "Add-on",
    "DeviceProtection": "Add-on", "TechSupport": "Add-on", "StreamingTV": "Add-on",
    "StreamingMovies": "Add-on", "Contract": "Contract length", "PaperlessBilling": "Gets bills online",
    "PaymentMethod": "How the customer pays",
}

st.set_page_config(page_title="Customer Churn Predictor", page_icon=":material/insights:", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ max-width: 1180px; padding: 2.2rem 1.5rem 3rem; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.015em; }}
  [class*="st-key-card"] {{ background: #FFFFFF; box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 6px 20px rgba(15,23,42,.04); }}
  [data-testid="stMetric"] {{ background: #FFFFFF; }}
  .muted {{ color: {MUTED}; }}
  .eyebrow {{ color: {MUTED}; font-size: .78rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }}
  .steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; margin: .25rem 0 1.25rem; }}
  .step {{ display: flex; gap: .75rem; align-items: flex-start; background: #FFFFFF; border: 1px solid #E2E8F0;
           border-radius: 16px; padding: .85rem 1rem; }}
  .step b {{ display: block; font-size: .95rem; }}
  .step span {{ color: {MUTED}; font-size: .86rem; line-height: 1.4; }}
  .num {{ flex: 0 0 28px; height: 28px; border-radius: 999px; background: #EFF6FF; color: {BLUE};
          display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: .85rem; }}
  .result-top {{ display: flex; align-items: center; gap: .9rem; flex-wrap: wrap; margin: .35rem 0 .2rem; }}
  .big {{ font-size: 3.4rem; font-weight: 700; line-height: 1; letter-spacing: -0.03em; }}
  .pill {{ display: inline-flex; align-items: center; gap: .4rem; padding: .35rem .85rem; border-radius: 999px;
           font-weight: 600; font-size: .9rem; }}
  .pill i {{ width: 8px; height: 8px; border-radius: 999px; display: inline-block; }}
  .gauge {{ position: relative; display: flex; height: 12px; border-radius: 999px; overflow: visible; margin: 1.4rem 0 .5rem; }}
  .gauge > div:first-child {{ border-radius: 999px 0 0 999px; }}
  .gauge > div:nth-child(3) {{ border-radius: 0 999px 999px 0; }}
  .gauge .marker {{ position: absolute; top: 50%; width: 22px; height: 22px; border-radius: 999px; background: #FFFFFF;
                    border: 5px solid; transform: translate(-50%, -50%); box-shadow: 0 2px 6px rgba(15,23,42,.2); }}
  .scale {{ position: relative; height: 1.2rem; font-size: .78rem; color: {MUTED}; }}
  .scale span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
  .scale span:first-child {{ transform: none; }} .scale span:last-child {{ transform: translateX(-100%); }}
  .zones {{ display: flex; gap: .4rem 1rem; flex-wrap: wrap; font-size: .82rem; color: {MUTED}; margin: .7rem 0 .4rem; }}
  .zones b {{ font-weight: 600; }}
  .drv {{ margin-bottom: .85rem; }}
  .drv-top {{ display: flex; justify-content: space-between; gap: .75rem; font-size: .92rem; margin-bottom: .3rem; }}
  .drv-track {{ position: relative; height: 10px; border-radius: 999px; background: #F1F5F9; }}
  .drv-track i {{ position: absolute; left: 50%; top: -3px; bottom: -3px; width: 2px; background: #CBD5E1; }}
  .drv-track div {{ position: absolute; top: 0; bottom: 0; border-radius: 999px; }}
  .action {{ display: flex; gap: .7rem; align-items: flex-start; padding: .7rem .9rem; border-radius: 14px;
             background: #F8FAFC; border: 1px solid #E2E8F0; margin-bottom: .5rem; font-size: .95rem; }}
  .note {{ border-radius: 16px; padding: .9rem 1rem; height: 100%; background: #FFFFFF; border: 1px solid #E2E8F0; }}
  .note b {{ display: block; margin-bottom: .25rem; }}
  .note span {{ color: {MUTED}; font-size: .9rem; line-height: 1.45; }}
  /* tabs: a large, clearly clickable pill switcher */
  [data-testid="stTabs"] [role="tablist"] {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .4rem;
      padding: .35rem; margin-bottom: 1.4rem; background: #E9EFF6; border: 1px solid #E2E8F0; border-radius: 999px; }}
  [data-testid="stTab"] {{ justify-content: center; height: auto; min-height: 48px; padding: .6rem 1rem; border-radius: 999px;
      color: #334155; cursor: pointer; transition: background .2s ease, color .2s ease, box-shadow .2s ease; }}
  [data-testid="stTab"] p {{ font-size: 1rem; font-weight: 600; text-align: center; }}
  [data-testid="stTab"] p span {{ margin-right: .35rem; font-size: 1.25em; vertical-align: -0.2em !important; }}
  [data-testid="stTab"]:hover {{ background: rgba(255,255,255,.65); color: #0F172A; }}
  [data-testid="stTab"][data-selected="true"] {{ background: #FFFFFF; color: {BLUE};
      box-shadow: 0 1px 2px rgba(15,23,42,.06), 0 4px 14px rgba(15,23,42,.10); }}
  [data-testid="stTab"][data-focus-visible="true"] {{ outline: 2px solid {BLUE}; outline-offset: 2px; }}
  [data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none; }}
  [class*="st-key-card"] h4 {{ font-size: 1.15rem; }}
  [class*="st-key-card"] h5 {{ font-size: 1.05rem; }}
  .mbar {{ display: none; }}
  @media (max-width: 700px) {{
    .mbar {{ display: flex; position: fixed; left: .75rem; right: .75rem; bottom: .75rem; z-index: 50;
             justify-content: space-between; align-items: center; gap: .5rem; padding: .8rem 1rem; border-radius: 999px;
             background: #FFFFFF; border: 1px solid #E2E8F0; color: #0F172A !important; text-decoration: none !important;
             box-shadow: 0 8px 24px rgba(15,23,42,.16); font-size: .92rem; }}
    .mbar__go {{ color: {BLUE}; font-weight: 600; white-space: nowrap; }}
    #result {{ scroll-margin-top: 5rem; }}
    [data-testid="stMetricLabel"] * {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{ flex-flow: row wrap !important; gap: .6rem !important; }}
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
        flex: 1 1 calc(50% - .3rem) !important; min-width: calc(50% - .3rem) !important; width: auto !important; }}
    [data-testid="stMetricValue"] {{ font-size: 1.75rem; }}
    .step {{ padding: .65rem .85rem; align-items: center; }}
    .step span:not(.num) {{ display: none; }}
    [data-testid="stTabs"] [role="tablist"] {{ border-radius: 22px; gap: .25rem; padding: .3rem; }}
    [data-testid="stTab"] {{ border-radius: 18px; padding: .5rem .35rem; min-height: 56px; }}
    [data-testid="stTab"] p {{ font-size: .86rem; line-height: 1.25; }}
    [data-testid="stTab"] p span {{ display: block !important; margin: 0 auto .15rem; }}
    .steps {{ grid-template-columns: 1fr; }}
    .big {{ font-size: 2.8rem; }}
    .block-container {{ padding: 1.4rem 1rem 6rem; }}  /* room for the result bar */
  }}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def raw_data():
    return pd.read_csv(RAW_PATH)


def steps_html(items):
    return "<div class='steps'>" + "".join(
        f"<div class='step'><span class='num'>{i}</span><div><b>{title}</b><span>{text}</span></div></div>"
        for i, (title, text) in enumerate(items, 1)) + "</div>"


def load_example(name):
    st.session_state.update(EXAMPLES[name])


def current_example():
    """Name of the example the form still matches exactly, if any."""
    s = st.session_state
    for name, values in EXAMPLES.items():
        if all(sorted(s.get(k) or []) == sorted(v) if isinstance(v, list) else s.get(k) == v
               for k, v in values.items()):
            return name
    return None


def customer_from_state():
    """Turn the form into one row of model inputs."""
    s = st.session_state
    yes = {True: "Yes", False: "No"}
    no_net = s.InternetService == "No"
    customer = {
        "tenure": int(s.tenure), "gender": s.gender, "Contract": s.Contract,
        "PaymentMethod": s.PaymentMethod, "PaperlessBilling": yes[s.PaperlessBilling],
        "InternetService": s.InternetService, "PhoneService": yes[s.PhoneService],
        "MultipleLines": yes[s.MultipleLines] if s.PhoneService else "No phone service",
    }
    for label, col in HOUSEHOLD.items():
        customer[col] = yes[label in s.household]
    customer["SeniorCitizen"] = int(customer["SeniorCitizen"] == "Yes")
    for label, col in ADDONS.items():
        customer[col] = "No internet service" if no_net else yes[label in s.addons]
    return customer


def result_card(result, avg):
    style = RISK[result["risk"]]
    pct, thr = result["probability"] * 100, result["threshold"] * 100
    flag = "Flagged for retention" if result["flagged"] else "Not flagged"
    return f"""
    <div class="eyebrow">Chance this customer leaves</div>
    <div class="result-top">
      <span class="big" style="color:{style['color']}">{pct:.0f}%</span>
      <span class="pill" style="background:{style['bg']};color:{style['color']}">
        <i style="background:{style['color']}"></i>{style['text']}</span>
    </div>
    <div style="margin-top:.4rem">About <b>{pct:.0f} in 100</b> customers like this one cancel.
      {style['meaning']} <span class="muted">· {flag}</span></div>
    <div class="gauge">
      <div style="width:{thr:.1f}%;background:#DCFCE7"></div>
      <div style="width:{50 - thr:.1f}%;background:#FEF3C7"></div>
      <div style="width:50%;background:#FEE2E2"></div>
      <span class="marker" style="left:{min(max(pct, 1.5), 98.5):.1f}%;border-color:{style['color']}"></span>
    </div>
    <div class="scale"><span style="left:0">0%</span><span style="left:{thr:.1f}%">{thr:.0f}% flag line</span>
      <span style="left:50%">50%</span><span style="left:100%">100%</span></div>
    <div class="zones"><span><b style="color:{GREEN}">Low</b> under {thr:.0f}%</span>
      <span><b style="color:{AMBER}">Medium</b> {thr:.0f}–50%</span><span><b style="color:{RED}">High</b> 50% and up</span>
      <span>Average customer: {avg:.0%}</span></div>
    """


def drivers_html(effects, n=6):
    """Diverging bars: right (red) raises the churn chance, left (green) lowers it."""
    eff = effects.head(n)
    reach = eff["effect"].abs().max() or 1
    rows = []
    for label, v in zip(eff["label"], eff["effect"]):
        color = RED if v > 0 else GREEN
        width = abs(v) / reach * 50
        left = 50 if v > 0 else 50 - width
        rows.append(f"<div class='drv'><div class='drv-top'><span>{label}</span>"
                    f"<b style='color:{color}'>{v:+.1f} pts</b></div><div class='drv-track'><i></i>"
                    f"<div style='left:{left:.1f}%;width:{max(width, 1):.1f}%;background:{color}'></div></div></div>")
    legend = (f"<div class='zones' style='margin:0 0 .8rem'><span><b style='color:{RED}'>●</b> Raises the risk</span>"
              f"<span><b style='color:{GREEN}'>●</b> Lowers the risk</span></div>")
    return legend + "".join(rows)


m = load_model()
S = m["summary"]
T = S["test"]

if "tenure" not in st.session_state:
    st.session_state.update(EXAMPLES["Medium risk"])

# ── header ─────────────────────────────────────────────────────────────────────
st.title("Customer Churn Predictor")
st.markdown(
    "<p class='muted' style='font-size:1.05rem;margin-top:-.4rem'>Find telecom customers who are likely to cancel, "
    "see <b>why</b>, and get a suggested next step. Trained on "
    f"{S['train_rows'] + S['test_rows']:,} real customer records (IBM Telco Customer Churn).</p>",
    unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Leavers caught", f"{T['recall']:.0%}", border=True,
          help="Of the test customers who really left, the share the model flagged.")
k2.metric("Flags that are right", f"{T['precision']:.0%}", border=True,
          help="Of the customers the model flagged, the share who really left.")
k3.metric("Ranking quality (ROC-AUC)", f"{T['roc_auc']:.2f}", border=True,
          help="How well the model ranks leavers above stayers. 0.5 is guessing, 1.0 is perfect.")
k4.metric("Average churn", f"{S['churn_rate']:.0%}", border=True,
          help="Share of all customers in the data who left.")
st.write("")

tab1, tab2, tab3 = st.tabs([":material/person_search: Check a customer", ":material/groups: Score a list",
                            ":material/verified: Model quality"])

# ── tab 1: one customer ────────────────────────────────────────────────────────
with tab1:
    st.markdown(steps_html([
        ("Pick an example or enter details", "Every change updates the result straight away."),
        ("Read the churn chance", "The colour shows the risk level; the bars show why."),
        ("Use the next step", "Suggested offers target the details that raise the risk."),
    ]), unsafe_allow_html=True)

    active = current_example()
    st.markdown("<span class='eyebrow'>Try an example customer</span>", unsafe_allow_html=True)
    ex = st.container(horizontal=True, gap="small")
    for name, icon in [("High risk", ":material/trending_up:"), ("Medium risk", ":material/trending_flat:"),
                       ("Low risk", ":material/trending_down:")]:
        ex.button(name, icon=icon, on_click=load_example, args=(name,),
                  type="primary" if name == active else "secondary")
    st.write("")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.container(border=True, key="card_contract"):
            st.markdown("#### :material/description: Contract and billing")
            st.segmented_control("Contract", CONTRACTS, key="Contract", required=True, width="stretch",
                                 help="Longer contracts usually mean lower churn.")
            st.selectbox("Payment method", PAYMENTS, key="PaymentMethod")
            st.toggle("Paperless billing (bills sent online)", key="PaperlessBilling")
            st.slider("Tenure: months with the company", 1, 72, key="tenure", format="%d months",
                      help="New customers leave much more often than long-standing ones.")

        with st.container(border=True, key="card_services"):
            st.markdown("#### :material/router: Services")
            st.segmented_control("Internet", INTERNET, key="InternetService", required=True, width="stretch",
                                 format_func=lambda v: "No internet" if v == "No" else v)
            no_net = st.session_state.InternetService == "No"
            st.pills("Add-ons", list(ADDONS), selection_mode="multi", key="addons", disabled=no_net,
                     help="Click to switch an add-on on or off." if not no_net else
                     "Add-ons need internet service.")
            if no_net:
                st.caption(":material/info: Add-ons need internet service, so they are not counted.")
            p1, p2 = st.columns(2)
            p1.toggle("Phone service", key="PhoneService")
            p2.toggle("Multiple lines", key="MultipleLines", disabled=not st.session_state.PhoneService)

        with st.container(border=True, key="card_customer"):
            st.markdown("#### :material/person: About the customer")
            st.pills("Household", list(HOUSEHOLD), selection_mode="multi", key="household")
            st.segmented_control("Gender", ["Female", "Male"], key="gender", required=True)

    result = predict_one(customer_from_state())
    with right:
        with st.container(border=True, key="card_result"):
            st.markdown(f"<div id='result' style='padding-bottom:.3rem'>{result_card(result, S['churn_rate'])}</div>",
                        unsafe_allow_html=True)

        with st.container(border=True, key="card_drivers"):
            st.markdown("#### :material/bar_chart: Why this result")
            st.caption("How much each detail moves the churn chance compared with a typical customer, in percentage points.")
            st.markdown(drivers_html(result["effects"]), unsafe_allow_html=True)

        with st.container(border=True, key="card_actions"):
            st.markdown("#### :material/lightbulb: Suggested next step")
            st.markdown("".join(
                f"<div class='action'><span class='num'>{i}</span><span>{a}</span></div>"
                for i, a in enumerate(result["actions"], 1)), unsafe_allow_html=True)

    # Phones only: a bar at the bottom shows the result and jumps to it
    risk = RISK[result["risk"]]
    st.markdown(f"<a class='mbar' href='#result'><span>Churn chance <b style='color:{risk['color']}'>"
                f"{result['probability']:.0%}</b> · {risk['text']}</span><span class='mbar__go'>See result ↓</span></a>",
                unsafe_allow_html=True)

# ── tab 2: a whole list ────────────────────────────────────────────────────────
with tab2:
    st.markdown(steps_html([
        ("Get the template", "Download the sample file to see the columns the app needs."),
        ("Upload your list", f"A CSV with up to {MAX_ROWS:,} customers. Extra columns, like an ID, are kept."),
        ("Review and download", "Customers are sorted from highest risk, with the main reason for each."),
    ]), unsafe_allow_html=True)

    sample = raw_data().drop(columns=[TARGET]).sample(25, random_state=7)
    with st.container(border=True, key="card_upload"):
        b1, b2 = st.columns(2)
        b1.download_button("Download the sample CSV", sample.to_csv(index=False).encode(), "churn_sample_customers.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        use_sample = b2.button("Try it with the sample list", icon=":material/play_arrow:", type="primary",
                               width="stretch")
        up = st.file_uploader("Or upload your own CSV", type=["csv"])

        with st.expander("Which columns does the file need?", icon=":material/table_chart:"):
            raw = raw_data()
            allowed = {c: ", ".join(sorted(raw[c].astype(str).unique())) for c in CATEGORICAL_COLS}
            allowed["tenure"] = "Whole number of months, e.g. 12"
            allowed["SeniorCitizen"] = "1 or 0"
            st.dataframe(pd.DataFrame([{"Column": c, "Meaning": MEANING[c], "Allowed values": allowed[c]}
                                       for c in FEATURES]),
                         hide_index=True, width="stretch")

    df_in = None
    if up is not None:
        try:
            df_in = pd.read_csv(up)
        except (ValueError, UnicodeDecodeError):
            st.error("Could not read that file. Please upload a comma-separated CSV.", icon=":material/error:")
    elif use_sample or st.session_state.get("use_sample"):
        st.session_state["use_sample"] = True
        df_in = sample

    if df_in is not None:
        if len(df_in) > MAX_ROWS:
            st.error(f"Please upload at most {MAX_ROWS:,} rows (this file has {len(df_in):,}).", icon=":material/error:")
        else:
            try:
                with st.spinner("Scoring customers…"):
                    scored = predict_batch(df_in)
            except ValueError as err:
                st.error(str(err), icon=":material/error:")
            else:
                counts = scored["risk"].value_counts()
                flagged = counts.get("High", 0) + counts.get("Medium", 0)
                st.markdown("#### :material/fact_check: Results")
                r1, r2, r3 = st.columns(3)
                r1.metric("Customers scored", f"{len(scored):,}", border=True, height="stretch")
                r2.metric("Flagged for retention", f"{flagged:,}", f"{flagged / len(scored):.0%} of the list",
                          delta_color="off", delta_arrow="off", border=True, height="stretch",
                          help="Medium and High risk: at or above the flag line.")
                r3.metric("High risk", f"{counts.get('High', 0):,}", border=True, height="stretch",
                          help="Churn chance of 50% or more.")

                show = st.segmented_control("Show risk level", ["All", "High", "Medium", "Low"], default="All",
                                            required=True)
                view = scored if show == "All" else scored[scored["risk"] == show]
                styled = view.style.map(
                    lambda v: f"color:{RISK[v]['color']};background-color:{RISK[v]['bg']};font-weight:600"
                    if v in RISK else "", subset=["risk"])
                st.dataframe(styled, hide_index=True, width="stretch", height=430, column_config={
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn chance", format="percent", min_value=0.0, max_value=1.0),
                    "risk": st.column_config.TextColumn("Risk"),
                    "main_reason": st.column_config.TextColumn("Main reason", help="The detail that raises the risk most."),
                    "customerID": st.column_config.TextColumn("Customer ID"),
                    **{c: LABELS[c] for c in FEATURES},
                })
                st.download_button("Download the scored list", scored.to_csv(index=False).encode(),
                                   "scored_customers.csv", "text/csv", icon=":material/download:", type="primary")

# ── tab 3: model quality ───────────────────────────────────────────────────────
with tab3:
    st.markdown(f"All numbers below come from **{S['test_rows']:,} customers the model never saw** while it was "
                "being built. They were held back and used once, at the very end.")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Leavers caught (recall)", f"{T['recall']:.0%}", border=True,
              help="Of the customers who really left, the share the model flagged.")
    q2.metric("Flags that are right (precision)", f"{T['precision']:.0%}", border=True,
              help="Of the flagged customers, the share who really left.")
    q3.metric("ROC-AUC", f"{T['roc_auc']:.3f}", border=True,
              help="Ranking quality across all thresholds. 0.5 is guessing, 1.0 is perfect.")
    q4.metric("Accuracy", f"{T['accuracy']:.0%}", border=True, help="Share of all customers classified correctly.")
    st.write("")

    notes = [
        ("The flag line is a business choice",
         f"At {S['threshold']:.0%} the model catches about {S['target_recall']:.0%} of leavers. About half of "
         "flags are false alarms, a fair trade when an offer costs far less than a lost customer."),
        ("The percentages are realistic",
         "When the model says 30%, about 30% of those customers really leave. The calibration chart shows this."),
        ("Accuracy is not the goal",
         f"Flagging nobody would also be about {1 - S['churn_rate']:.0%} accurate, yet catch zero leavers. "
         "Leavers caught and flags that are right matter more."),
    ]
    st.markdown("<div class='steps'>" + "".join(f"<div class='note'><b>{t}</b><span>{d}</span></div>"
                                                for t, d in notes) + "</div>", unsafe_allow_html=True)

    charts = [
        ("02_confusion_matrix.png", "What happened to the test customers", "Each box counts customers at the flag line."),
        ("04_calibration.png", "Predicted chance vs reality", "Dots near the dashed line mean realistic percentages."),
        ("03_roc_pr_curves.png", "Ranking quality", "Higher and further left is better."),
        ("05_top_drivers.png", "What the model relies on most", "How much worse it gets if a detail is scrambled."),
    ]
    for row in (charts[:2], charts[2:]):
        cols = st.columns(2)
        for col, (name, title, cap) in zip(cols, row):
            with col.container(border=True, key=f"card_{name[:2]}"):
                st.markdown(f"##### {title}")
                st.caption(cap)
                st.image(os.path.join(PLOT_DIR, name), width="stretch")

    with st.expander("How it was built", icon=":material/construction:"):
        cv = ", ".join(f"{k} {v:.3f}" for k, v in S["cv_auc"].items())
        st.markdown(
            "1. **Cleaning:** removed 11 brand-new customers with no billing history and the ID column.\n"
            "2. **Inputs:** tenure, contract, services, billing and household details. Monthly and total charges "
            "were left out: the bill is set by the services chosen, so they added no accuracy and made the "
            "explanations contradict each other.\n"
            "3. **Fair comparison:** each model is one pipeline (scaling, encoding, model), tuned with 5-fold "
            f"cross-validation on the training data only. Cross-validated ROC-AUC: {cv}.\n"
            f"4. **Chosen model:** {S['model_name']}. No synthetic oversampling, so the percentages match the real "
            f"{S['churn_rate']:.0%} churn rate.\n"
            "5. **Flag line** picked from out-of-fold predictions, then the model was tested once on the held-out set.")
    with st.expander("Words used in this app", icon=":material/menu_book:"):
        st.markdown(
            "- **Churn:** a customer cancelling their service.\n"
            "- **Churn chance:** the model's estimate that this customer will cancel.\n"
            f"- **Flag line:** the churn chance ({S['threshold']:.0%}) at which a customer is flagged for retention.\n"
            "- **Recall (leavers caught):** of those who left, how many were flagged.\n"
            "- **Precision (flags that are right):** of those flagged, how many really left.\n"
            "- **ROC-AUC:** how well the model ranks leavers above stayers (0.5 = guessing, 1.0 = perfect).\n"
            "- **Percentage points:** the change in churn chance, e.g. 20% to 30% is +10 points.")
    with st.expander("Limits", icon=":material/info:"):
        st.markdown(
            "- A public sample from one telecom company at one point in time. Retrain on the company's own recent "
            "data before real use.\n"
            "- About half of flagged customers would have stayed anyway. Set the flag line from the real cost of an "
            "offer versus a lost customer.\n"
            "- The explanations show what the model relies on, not proven causes.")

st.divider()
st.caption(f"Built with Python, pandas, scikit-learn and Streamlit · Data: IBM Telco Customer Churn · "
           f"[Code on GitHub]({REPO_URL})")
