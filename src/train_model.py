"""
Step 3: train, compare and save the churn model.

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

Run from anywhere:  python src/train_model.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (BLUE, CATEGORICAL_COLS, CLEAN_PATH, FEATURES, GREEN, GREY, INK, LABELS, METRICS_PATH,
                    MODEL_PATH, NUMERIC_COLS, PLOT_DIR, RED, ROOT, TARGET, chart_style, save_chart)

plt = chart_style()

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_RECALL = 0.80          # business goal: catch 8 in 10 customers who leave
BACKGROUND_N = 100            # typical customers used to explain a prediction
CHART_SIZE = (7, 4.4)         # same size for the four test-set charts, so they look alike side by side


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
    save_chart(plt, fig, PLOT_DIR, name)


# ── main steps ──────────────────────────────────────────────────────────────
def load():
    if not os.path.exists(CLEAN_PATH):
        sys.exit("Cleaned data not found. Run  python src/data_cleaning.py  first.")
    df = pd.read_csv(CLEAN_PATH)
    X = df[FEATURES]
    y = df[TARGET].astype(int)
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


def explain_background(X_tr):
    """Typical customers the app compares against to explain a prediction.

    For each input, the app swaps the customer's value for these customers' values and measures
    how much the churn chance moves. Positive = this value raises the risk.
    """
    return X_tr.sample(BACKGROUND_N, random_state=RANDOM_STATE).reset_index(drop=True)


def plots(results, best, model, threshold, X_te, y_te):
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
    ax.set_title("Model comparison")
    ax.invert_yaxis()
    save(fig, "01_model_comparison.png")

    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= threshold).astype(int)
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=CHART_SIZE)
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("soft_blue", ["#EFF6FF", BLUE]), aspect="auto")
    ax.grid(False)
    labels = [["Stayed, not flagged", "Stayed, flagged"], ["Left, missed", "Left, caught"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["Stayed", "Left"])
    ax.set_title(f"Test set at threshold {threshold:.2f}")
    save(fig, "02_confusion_matrix.png")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=CHART_SIZE)
    fpr, tpr, _ = roc_curve(y_te, prob)
    a1.plot(fpr, tpr, color=BLUE, lw=2, label=f"AUC {roc_auc_score(y_te, prob):.3f}")
    a1.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    a1.set(xlabel="False positive rate", ylabel="True positive rate")
    a1.set_title("ROC curve")
    a1.legend(loc="lower right")
    p, r, _ = precision_recall_curve(y_te, prob)
    a2.plot(r, p, color=RED, lw=2, label=f"AP {average_precision_score(y_te, prob):.3f}")
    a2.axhline(y_te.mean(), ls="--", color=GREY, lw=1, label=f"Base rate {y_te.mean():.2f}")
    a2.set(xlabel="Recall", ylabel="Precision")
    a2.set_title("Precision-recall")
    a2.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "03_roc_pr_curves.png")

    frac, mean_pred = calibration_curve(y_te, prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=CHART_SIZE)
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1, label="Perfect")
    ax.plot(mean_pred, frac, "o-", color=GREEN, lw=2, label="Model")
    ax.set(xlabel="Predicted probability", ylabel="Actual churn rate")
    ax.set_title("Calibration on the test set")
    ax.legend()
    save(fig, "04_calibration.png")

    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                 random_state=RANDOM_STATE, n_jobs=-1)
    s = pd.Series(imp.importances_mean, index=X_te.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=CHART_SIZE)
    ax.barh([LABELS[c] for c in s.index], s.values, color=BLUE, height=0.6)
    ax.set_xlabel("Drop in ROC-AUC when the factor is shuffled (test set)")
    ax.set_title("Which factors matter most")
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

    plots(results, best, model, threshold, X_te, y_te)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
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
                 "background": explain_background(X_tr), "numeric_cols": NUMERIC_COLS,
                 "categorical_cols": CATEGORICAL_COLS}, MODEL_PATH, compress=3)
    with open(METRICS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[6] Saved {os.path.relpath(MODEL_PATH, ROOT)} ({os.path.getsize(MODEL_PATH) / 1024:.0f} KB) "
          f"and {os.path.relpath(METRICS_PATH, ROOT)}")


if __name__ == "__main__":
    main()
