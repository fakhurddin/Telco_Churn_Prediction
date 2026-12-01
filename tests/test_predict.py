"""Tests for src/predict.py: scoring, risk levels, explanations and input checks."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from config import FEATURES, RAW_PATH  # noqa: E402
from predict import describe, load_model, predict_batch, predict_one, prepare, risk_level  # noqa: E402

HIGH_RISK = dict(tenure=2, SeniorCitizen=0, gender="Female", Partner="No", Dependents="No",
                 PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
                 OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
                 StreamingTV="Yes", StreamingMovies="Yes", Contract="Month-to-month",
                 PaperlessBilling="Yes", PaymentMethod="Electronic check")
LOW_RISK = dict(HIGH_RISK, tenure=60, Partner="Yes", Dependents="Yes", InternetService="DSL",
                OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="Yes", TechSupport="Yes",
                StreamingTV="No", StreamingMovies="No", Contract="Two year", PaperlessBilling="No",
                PaymentMethod="Bank transfer (automatic)")


def test_risk_levels_follow_the_flag_line():
    assert risk_level(0.10, 0.27) == "Low"
    assert risk_level(0.27, 0.27) == "Medium"
    assert risk_level(0.49, 0.27) == "Medium"
    assert risk_level(0.50, 0.27) == "High"


def test_describe_is_readable():
    assert describe("tenure", 1) == "Tenure: 1 month"
    assert describe("tenure", 14) == "Tenure: 14 months"
    assert describe("SeniorCitizen", 1) == "Senior citizen: Yes"
    assert describe("Contract", "Two year") == "Contract: Two year"


def test_prepare_rejects_missing_columns_and_bad_numbers():
    with pytest.raises(ValueError, match="Missing columns"):
        prepare(pd.DataFrame({"tenure": [1]}))
    bad = pd.DataFrame([dict(HIGH_RISK, tenure="abc")])
    with pytest.raises(ValueError, match="non-numeric"):
        prepare(bad)


def test_high_and_low_risk_customers():
    high, low = predict_one(HIGH_RISK), predict_one(LOW_RISK)
    assert 0.0 <= low["probability"] < high["probability"] <= 1.0
    assert high["risk"] == "High" and high["flagged"]
    assert low["risk"] == "Low" and not low["flagged"]
    assert low["actions"] == ["No action needed. Keep the usual engagement."]
    assert 1 <= len(high["actions"]) <= 4


def test_explanations_cover_every_input_and_are_sorted():
    effects = predict_one(HIGH_RISK)["effects"]
    assert sorted(effects["feature"]) == sorted(FEATURES)
    sizes = effects["effect"].abs().tolist()
    assert sizes == sorted(sizes, reverse=True)


def test_batch_scoring_sorts_by_risk_and_keeps_extra_columns():
    customers = pd.read_csv(RAW_PATH).drop(columns=["Churn"]).head(20)
    scored = predict_batch(customers)
    assert list(scored.columns[:3]) == ["churn_probability", "risk", "main_reason"]
    assert "customerID" in scored.columns and len(scored) == 20
    assert scored["churn_probability"].is_monotonic_decreasing
    threshold = load_model()["threshold"]
    assert all(risk_level(p, threshold) == r for p, r in zip(scored["churn_probability"], scored["risk"]))
