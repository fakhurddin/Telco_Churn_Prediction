"""
train_model.py
==============
Train, compare and save the churn model.

Method (kept deliberately simple and leak-free):
  1. Load the cleaned data and hold out a stratified 20% test set.
     The test set is used exactly once, at the very end.
  2. Every candidate model is a single scikit-learn Pipeline
     (scaling + one-hot encoding + classifier), so preprocessing is
     re-fitted inside each cross-validation fold.
  3. Candidates are tuned and compared with 5-fold cross-validation
     on the training set only (ROC-AUC).
  4. No synthetic oversampling: the model learns the real churn rate,
     so its probabilities stay realistic. Tree models are calibrated
     only if that clearly improves the Brier score.
  5. A decision threshold is chosen from out-of-fold predictions:
     the highest cut-off that still catches TARGET_RECALL of churners.
  6. The chosen model is refitted on the full training set, evaluated
     once on the test set, and saved as one file with its threshold,
     metrics and what the app needs to explain predictions.

Run from the project root:
    python src/train_model.py
"""

import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ── settings ────────────────────────────────────────────────────────────────
CLEAN_PATH = os.path.join("data", "telco_churn_clean.csv")
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "churn_model.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
PLOT_DIR = os.path.join("data", "model_plots")

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_RECALL = 0.80          # business goal: catch 8 in 10 customers who leave
BACKGROUND_N = 100            # typical customers used to explain a prediction

# MonthlyCharges and TotalCharges are left out on purpose: the monthly bill is almost
# fully set by the services chosen, and TotalCharges ~= tenure x MonthlyCharges.
# Keeping them added no accuracy (CV ROC-AUC 0.846 vs 0.845) but made the
# explanations contradict each other (e.g. "higher bill lowers churn").
NUMERIC_COLS = ["tenure", "SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
TARGET_COL = "Churn"
LABELS = {
    "tenure": "Tenure", "SeniorCitizen": "Senior citizen", "gender": "Gender", "Partner": "Partner",
    "Dependents": "Dependents", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}

# chart style
BG, INK, MUTED = "#FFFFFF", "#1F2937", "#6B7280"
RED, BLUE, GREEN, AMBER, GREY = "#E5484D", "#3B82F6", "#16A34A", "#D97706", "#9CA3AF"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": "#D1D5DB",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#EEF0F3", "grid.linewidth": 0.8,
    "font.size": 10,
})


# ── helpers ─────────────────────────────────────────────────────────────────
def preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )


def candidates():
    """Each candidate: (pipeline, small tuning grid, needs calibration)."""
    return {
        "Logistic Regression": (
            Pipeline([("prep", preprocessor()),
                      ("model", LogisticRegression(max_iter=2000))]),
            {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0]},
            False,
        ),
        "Random Forest": (
            Pipeline([("prep", preprocessor()),
                      ("model", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                       random_state=RANDOM_STATE))]),
            {"model__max_depth": [6, 10, None], "model__min_samples_leaf": [5, 20]},
            True,
        ),
        "Gradient Boosting": (
            Pipeline([("prep", preprocessor()),
                      ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE))]),
            {"model__learning_rate": [0.03, 0.1], "model__max_depth": [3, 6],
             "model__max_iter": [200]},
            True,
        ),
    }


def metrics_at(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
    }


def pick_threshold(y_true, prob, target_recall):
    """Highest cut-off whose recall is still >= target (fewest false alarms)."""
    best = 0.5
    for t in np.round(np.arange(0.05, 0.951, 0.005), 3):
        if recall_score(y_true, (prob >= t).astype(int)) >= target_recall:
            best = float(t)
    return best


def save(fig, name):
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"    saved {path}")


# ── main steps ──────────────────────────────────────────────────────────────
def load():
    if not os.path.exists(CLEAN_PATH):
        sys.exit(f"'{CLEAN_PATH}' not found. Run  python src/data_cleaning.py  first.")
    df = pd.read_csv(CLEAN_PATH)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"[1] {len(df):,} customers, churn rate {y.mean():.1%}")
    print(f"    train {len(X_tr):,} | test {len(X_te):,} (held out until the end)")
    return X_tr, X_te, y_tr, y_te


def compare(X_tr, y_tr):
    print(f"\n[2] Tuning and comparing models with {CV_FOLDS}-fold CV (train set only)")
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, (pipe, grid, calibrate) in candidates().items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        i = gs.best_index_
        results[name] = {
            "estimator": gs.best_estimator_, "params": gs.best_params_,
            "cv_auc": gs.cv_results_["mean_test_score"][i],
            "cv_std": gs.cv_results_["std_test_score"][i], "calibrate": calibrate,
        }
        print(f"    {name:<20} CV ROC-AUC {results[name]['cv_auc']:.4f} "
              f"± {results[name]['cv_std']:.4f}   {gs.best_params_}")
    best = max(results, key=lambda n: results[n]["cv_auc"])
    # Prefer the simpler, explainable model when the difference is within noise
    lr = results["Logistic Regression"]
    if best != "Logistic Regression" and results[best]["cv_auc"] - lr["cv_auc"] < results[best]["cv_std"]:
        print(f"    {best} is ahead by less than one std; keeping Logistic Regression (simpler, explainable)")
        best = "Logistic Regression"
    print(f"    chosen: {best}")
    return results, best


def finalize(results, best, X_tr, y_tr):
    """Calibrate only if it clearly improves probability quality, then pick the threshold."""
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    est = results[best]["estimator"]
    oof = cross_val_predict(est, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    if results[best]["calibrate"]:
        cal = CalibratedClassifierCV(est, method="sigmoid", cv=CV_FOLDS)
        oof_cal = cross_val_predict(cal, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        b_raw, b_cal = brier_score_loss(y_tr, oof), brier_score_loss(y_tr, oof_cal)
        print(f"\n    Brier score  raw {b_raw:.4f} | calibrated {b_cal:.4f}")
        if b_raw - b_cal >= 0.002:
            est, oof = cal, oof_cal
            print("    using calibrated probabilities")
        else:
            print("    raw probabilities are already well calibrated; keeping the simpler model")
    threshold = pick_threshold(y_tr, oof, TARGET_RECALL)
    print(f"\n[3] Decision threshold from out-of-fold predictions: {threshold:.3f} "
          f"(catches >= {TARGET_RECALL:.0%} of churners on training folds)")
    est.fit(X_tr, y_tr)
    return est, threshold


def explain_info(model, X_tr):
    """What the app needs to explain one prediction, for any model.

    For each input we swap the customer's value for the values of BACKGROUND_N
    typical training customers and measure how much the churn probability moves.
    Positive = this value raises the risk compared with a typical customer.
    """
    return {"kind": "swap", "background": X_tr.sample(BACKGROUND_N, random_state=RANDOM_STATE).reset_index(drop=True)}


def plots(results, best, model, threshold, X_te, y_te, info):
    print("\n[5] Charts")
    names = list(results)
    aucs = [results[n]["cv_auc"] for n in names]
    stds = [results[n]["cv_std"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = [BLUE if n == best else GREY for n in names]
    ax.barh(names, aucs, xerr=stds, color=colors, height=0.55, capsize=3)
    for i, v in enumerate(aucs):
        ax.text(v + stds[i] + 0.003, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.set_xlim(0.78, 0.88)
    ax.set_xlabel("Cross-validated ROC-AUC (train set)")
    ax.set_title("Model comparison", loc="left", fontweight="bold", color=INK)
    ax.invert_yaxis()
    save(fig, "01_model_comparison.png")

    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    labels = [["Stayed, not flagged", "Stayed, flagged"], ["Left, missed", "Left, caught"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=9)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["Stayed", "Left"])
    ax.set_title(f"Test set at threshold {threshold:.2f}", loc="left", fontweight="bold", color=INK)
    save(fig, "02_confusion_matrix.png")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    fpr, tpr, _ = roc_curve(y_te, prob)
    a1.plot(fpr, tpr, color=BLUE, lw=2, label=f"AUC {roc_auc_score(y_te, prob):.3f}")
    a1.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate")
    a1.set_title("ROC curve (test)", loc="left", fontweight="bold", color=INK); a1.legend(loc="lower right")
    p, r, _ = precision_recall_curve(y_te, prob)
    a2.plot(r, p, color=RED, lw=2, label=f"AP {average_precision_score(y_te, prob):.3f}")
    a2.axhline(y_te.mean(), ls="--", color=GREY, lw=1, label=f"Base rate {y_te.mean():.2f}")
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision")
    a2.set_title("Precision-recall (test)", loc="left", fontweight="bold", color=INK); a2.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "03_roc_pr_curves.png")

    frac, mean_pred = calibration_curve(y_te, prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="Perfect")
    ax.plot(mean_pred, frac, "o-", color=GREEN, lw=2, label="Model")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Actual churn rate")
    ax.set_title("Calibration (test)", loc="left", fontweight="bold", color=INK); ax.legend()
    save(fig, "04_calibration.png")

    from sklearn.inspection import permutation_importance
    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                 random_state=RANDOM_STATE, n_jobs=-1)
    s = pd.Series(imp.importances_mean, index=X_te.columns).sort_values().tail(10)
    nice = {c: LABELS.get(c, c) for c in s.index}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([nice[c] for c in s.index], s.values, color=BLUE, height=0.6)
    ax.set_xlabel("Drop in ROC-AUC when the factor is shuffled (test set)")
    ax.set_title("Which factors matter most", loc="left", fontweight="bold", color=INK)
    save(fig, "05_top_drivers.png")


def main():
    print("=" * 64 + "\n  Customer churn model: training\n" + "=" * 64)
    X_tr, X_te, y_tr, y_te = load()
    results, best = compare(X_tr, y_tr)
    model, threshold = finalize(results, best, X_tr, y_tr)

    test = metrics_at(y_te, model.predict_proba(X_te)[:, 1], threshold)
    print(f"\n[4] Final test-set result ({best}, threshold {threshold:.2f}) — evaluated once")
    for k, v in test.items():
        print(f"    {k:<10} {v:.4f}")

    info = explain_info(model, X_tr)
    plots(results, best, model, threshold, X_te, y_te, info)

    os.makedirs(MODELS_DIR, exist_ok=True)
    summary = {
        "model_name": best,
        "params": {k.replace("model__", ""): v for k, v in results[best]["params"].items()},
        "threshold": threshold,
        "target_recall": TARGET_RECALL,
        "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
        "churn_rate": float(pd.concat([y_tr, y_te]).mean()),
        "cv_auc": {n: round(float(r["cv_auc"]), 4) for n, r in results.items()},
        "test": {k: round(float(v), 4) for k, v in test.items()},
    }
    joblib.dump({"pipeline": model, "threshold": threshold, "summary": summary,
                 "explain": info, "numeric_cols": NUMERIC_COLS,
                 "categorical_cols": CATEGORICAL_COLS}, MODEL_PATH, compress=3)
    with open(METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[6] Saved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1024:.0f} KB) and {METRICS_PATH}")


if __name__ == "__main__":
    main()
