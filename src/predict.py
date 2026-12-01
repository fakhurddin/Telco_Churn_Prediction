"""
Score customers with the saved model and explain each result.

    from predict import predict_one, predict_batch

Quick self-test from anywhere:  python src/predict.py
"""

import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from config import CATEGORICAL_COLS, FEATURES, LABELS, MODEL_PATH

# Each retention action is tied to an input value that raises the risk.
# (input, value that triggers it or None for "any value", action)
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
NEW_CUSTOMER_MONTHS = 12   # the onboarding action only applies to customers this new
MAX_ACTIONS = 4


@lru_cache(maxsize=1)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run  python run_pipeline.py  first.")
    return joblib.load(MODEL_PATH)


def risk_level(prob, threshold):
    """Low below the flag line, High from 50%, Medium in between."""
    if prob < threshold:
        return "Low"
    return "High" if prob >= 0.5 else "Medium"


def describe(col, value):
    """Readable text for one input, e.g. 'Tenure: 2 months'."""
    if col == "tenure":
        months = int(value)
        return f"Tenure: {months} month{'' if months == 1 else 's'}"
    if col == "SeniorCitizen":
        return f"Senior citizen: {'Yes' if int(value) == 1 else 'No'}"
    return f"{LABELS[col]}: {value}"


def prepare(data):
    """Accept a dict or DataFrame and return clean model inputs. Raises ValueError on bad data."""
    df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    for c in ["tenure", "SeniorCitizen"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype(str).str.strip()
    bad = df[["tenure", "SeniorCitizen"]].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) have an empty or non-numeric tenure or SeniorCitizen.")
    return df[FEATURES].reset_index(drop=True)


def swap_effects(rows, probs, background):
    """How much each input moves each customer's churn chance (in points, 0-1 scale).

    Each input is swapped for the values of typical customers; the average drop in the
    churn chance is that input's effect. Positive = the customer's value raises the risk.
    Returns an array of shape (customers, inputs).
    """
    pipe = load_model()["pipeline"]
    n, k = len(rows), len(background)
    repeated = rows.loc[rows.index.repeat(k)].reset_index(drop=True)
    effects = np.zeros((n, len(FEATURES)))
    for j, col in enumerate(FEATURES):
        swapped = repeated.copy()
        swapped[col] = np.tile(background[col].values, n)
        effects[:, j] = probs - pipe.predict_proba(swapped)[:, 1].reshape(n, k).mean(axis=1)
    return effects


def recommendations(row, effects, level):
    """Up to MAX_ACTIONS retention actions for the inputs that raise this customer's risk."""
    if level == "Low":
        return ["No action needed. Keep the usual engagement."]
    out = []
    for feat in effects.loc[effects["effect"] > 0.5, "feature"]:
        value = row[feat]
        for f, trigger, text in ACTIONS:
            if f != feat or text in out:
                continue
            if f == "tenure" and int(value) > NEW_CUSTOMER_MONTHS:
                continue
            if trigger is None or value == trigger:
                out.append(text)
    return out[:MAX_ACTIONS] or ["Reach out with a personal retention offer."]


def predict_one(customer):
    """Churn chance, risk level, the effect of every input and suggested actions for one customer."""
    m = load_model()
    rows = prepare(customer)
    prob = float(m["pipeline"].predict_proba(rows)[:, 1][0])
    level = risk_level(prob, m["threshold"])
    row = rows.iloc[0]
    effects = pd.DataFrame({
        "feature": FEATURES,
        "label": [describe(c, row[c]) for c in FEATURES],
        "effect": swap_effects(rows, prob, m["background"])[0] * 100,
    })
    effects = effects.reindex(effects["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {
        "probability": prob,
        "threshold": m["threshold"],
        "flagged": prob >= m["threshold"],
        "risk": level,
        "effects": effects,
        "actions": recommendations(row, effects, level),
    }


def predict_batch(df):
    """Score a list: adds churn_probability, risk and main_reason, sorted from highest risk."""
    m = load_model()
    rows = prepare(df)
    probs = m["pipeline"].predict_proba(rows)[:, 1]
    # Fewer comparison customers for big lists keeps scoring fast
    background = m["background"].head(25 if len(rows) <= 1000 else 10)
    effects = swap_effects(rows, probs, background)
    top = effects.argmax(axis=1)
    reasons = [describe(FEATURES[j], rows.iloc[i, j]) if effects[i, j] > 0.005 else ""
               for i, j in enumerate(top)]

    out = df.reset_index(drop=True).copy()
    out.insert(0, "churn_probability", np.round(probs, 3))
    out.insert(1, "risk", [risk_level(p, m["threshold"]) for p in probs])
    out.insert(2, "main_reason", reasons)
    return out.sort_values("churn_probability", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    example = dict(tenure=2, SeniorCitizen=0, gender="Female", Partner="No", Dependents="No",
                   PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
                   OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
                   StreamingTV="Yes", StreamingMovies="Yes", Contract="Month-to-month",
                   PaperlessBilling="Yes", PaymentMethod="Electronic check")
    r = predict_one(example)
    print(f"High-risk example: {r['probability']:.1%} ({r['risk']}, flagged={r['flagged']})")
    for _, e in r["effects"].head(4).iterrows():
        print(f"   {e['effect']:+5.1f} pts  {e['label']}")
    for a in r["actions"]:
        print("   ->", a)
