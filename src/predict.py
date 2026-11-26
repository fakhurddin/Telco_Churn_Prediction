"""
predict.py
==========
Load the trained churn model once and score customers.

    from predict import predict_one, predict_batch
    result = predict_one({...customer fields...})

Run a quick self-test from the project root:
    python src/predict.py
"""

import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "churn_model.joblib")

LABELS = {
    "tenure": "Tenure", "SeniorCitizen": "Senior citizen", "gender": "Gender", "Partner": "Partner",
    "Dependents": "Dependents", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}

RISK_STYLE = {
    "Low": {"color": "#16A34A", "text": "Low risk"},
    "Medium": {"color": "#D97706", "text": "Medium risk"},
    "High": {"color": "#E5484D", "text": "High risk"},
}

# (feature, value or None for "any") -> retention action, used only for at-risk customers
ACTIONS = [
    ("Contract", "Month-to-month", "Offer a discounted 1- or 2-year contract."),
    ("tenure", None, "New customer: plan an onboarding check-in during the first 3 months."),
    ("InternetService", "Fiber optic", "Check fiber service quality and whether the price feels fair."),
    ("OnlineSecurity", "No", "Offer a free trial of Online Security."),
    ("TechSupport", "No", "Offer 3 months of free Tech Support."),
    ("PaymentMethod", "Electronic check", "Encourage automatic payment by card or bank transfer."),
    ("OnlineBackup", "No", "Bundle Online Backup at a discount."),
    ("DeviceProtection", "No", "Bundle Device Protection at a discount."),
    ("SeniorCitizen", 1, "Offer a priority support line for senior customers."),
    ("Partner", "No", "Suggest a family or shared plan."),
    ("Dependents", "No", "Suggest a family or shared plan."),
    ("StreamingTV", "Yes", "Review whether the streaming bundle still feels good value."),
    ("StreamingMovies", "Yes", "Review whether the streaming bundle still feels good value."),
    ("PaperlessBilling", "Yes", "Send a clear monthly summary of usage and savings."),
]


@lru_cache(maxsize=1)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run: python src/data_cleaning.py && python src/train_model.py")
    return joblib.load(MODEL_PATH)


def feature_cols():
    m = load_model()
    return m["numeric_cols"] + m["categorical_cols"]


def risk_level(prob, threshold):
    if prob < threshold:
        return "Low"
    return "High" if prob >= 0.5 else "Medium"


def describe(col, value):
    if col == "tenure":
        return f"Tenure: {int(value)} month{'s' if int(value) != 1 else ''}"
    if col == "SeniorCitizen":
        return f"Senior citizen: {'Yes' if int(value) == 1 else 'No'}"
    return f"{LABELS.get(col, col)}: {value}"


def explain(row, n_background=None):
    """Probability change caused by each input versus typical customers (percentage points)."""
    m = load_model()
    cols = feature_cols()
    bg = m["explain"]["background"]
    if n_background:
        bg = bg.head(n_background)
    base_p = m["pipeline"].predict_proba(row[cols])[:, 1][0]
    blocks = []
    for c in cols:
        b = pd.DataFrame([row[cols].iloc[0].to_dict()] * len(bg))
        b[c] = bg[c].values
        blocks.append(b)
    probs = m["pipeline"].predict_proba(pd.concat(blocks, ignore_index=True)[cols])[:, 1]
    probs = probs.reshape(len(cols), len(bg)).mean(axis=1)
    effects = pd.DataFrame({
        "feature": cols,
        "label": [describe(c, row.iloc[0][c]) for c in cols],
        "effect": (base_p - probs) * 100,
    })
    return effects.reindex(effects["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def recommendations(row, effects, level):
    if level == "Low":
        return ["No action needed. Keep the usual engagement."]
    raising = effects[effects["effect"] > 0.5]["feature"].tolist()
    out = []
    for feat in raising:
        for f, v, text in ACTIONS:
            if f != feat or text in out:
                continue
            val = row.iloc[0][f]
            if f == "tenure" and int(val) > 12:
                continue
            if v is None or val == v:
                out.append(text)
    return out[:4] or ["Reach out with a personal retention offer."]


def prepare(data):
    """Accept a dict or DataFrame, return a DataFrame with the model's columns."""
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
    missing = [c for c in feature_cols() if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    for c in load_model()["categorical_cols"]:
        df[c] = df[c].astype(str).str.strip()
    bad = df[["tenure", "SeniorCitizen"]].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) have an empty or non-numeric tenure / SeniorCitizen.")
    return df


def predict_one(customer):
    m = load_model()
    row = prepare(customer)
    prob = float(m["pipeline"].predict_proba(row[feature_cols()])[:, 1][0])
    level = risk_level(prob, m["threshold"])
    effects = explain(row)
    return {
        "probability": prob,
        "threshold": m["threshold"],
        "flagged": prob >= m["threshold"],
        "risk": level,
        "effects": effects,
        "actions": recommendations(row, effects, level),
    }


def main_reasons(data, probs):
    """Vectorised: the input that raises each customer's risk the most."""
    m = load_model()
    cols = feature_cols()
    k = 25 if len(data) <= 1000 else 10
    bg = m["explain"]["background"].head(k)
    base = data[cols].reset_index(drop=True)
    n = len(base)
    rep = base.loc[base.index.repeat(k)].reset_index(drop=True)
    effects = np.zeros((n, len(cols)))
    for j, c in enumerate(cols):
        swapped = rep.copy()
        swapped[c] = np.tile(bg[c].values, n)
        p = m["pipeline"].predict_proba(swapped)[:, 1].reshape(n, k).mean(axis=1)
        effects[:, j] = probs - p
    reasons = []
    for i in range(n):
        j = int(np.argmax(effects[i]))
        reasons.append(describe(cols[j], base.iloc[i][cols[j]]) if effects[i, j] > 0.005 else "")
    return reasons


def predict_batch(df, explain_rows=True):
    m = load_model()
    data = prepare(df)
    probs = m["pipeline"].predict_proba(data[feature_cols()])[:, 1]
    out = df.copy()
    out.insert(0, "churn_probability", np.round(probs, 3))
    out.insert(1, "risk", [risk_level(p, m["threshold"]) for p in probs])
    if explain_rows:
        out.insert(2, "main_reason", main_reasons(data, probs))
    return out.sort_values("churn_probability", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    examples = {
        "High-risk example": dict(tenure=2, SeniorCitizen=0, gender="Female", Partner="No", Dependents="No",
                                  PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
                                  OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
                                  StreamingTV="Yes", StreamingMovies="Yes", Contract="Month-to-month",
                                  PaperlessBilling="Yes", PaymentMethod="Electronic check"),
        "Low-risk example": dict(tenure=60, SeniorCitizen=0, gender="Male", Partner="Yes", Dependents="Yes",
                                 PhoneService="Yes", MultipleLines="Yes", InternetService="DSL",
                                 OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes",
                                 StreamingTV="No", StreamingMovies="No", Contract="Two year",
                                 PaperlessBilling="No", PaymentMethod="Bank transfer (automatic)"),
    }
    for name, c in examples.items():
        r = predict_one(c)
        print(f"\n{name}: {r['probability']:.1%}  ({r['risk']}, flagged={r['flagged']})")
        for _, e in r["effects"].head(4).iterrows():
            print(f"   {e['effect']:+5.1f} pts  {e['label']}")
        for a in r["actions"]:
            print("   ->", a)
