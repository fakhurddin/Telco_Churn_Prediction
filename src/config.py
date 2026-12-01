"""Settings shared by every step: file paths, the model's inputs and chart colours."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_PATH = os.path.join(ROOT, "data", "telco_churn.csv")
CLEAN_PATH = os.path.join(ROOT, "data", "telco_churn_clean.csv")
EDA_DIR = os.path.join(ROOT, "data", "eda_plots")
PLOT_DIR = os.path.join(ROOT, "data", "model_plots")
MODEL_PATH = os.path.join(ROOT, "models", "churn_model.joblib")
METRICS_PATH = os.path.join(ROOT, "models", "metrics.json")

TARGET = "Churn"

# MonthlyCharges and TotalCharges are left out on purpose: the monthly bill is set by the
# services chosen, and TotalCharges is roughly tenure x MonthlyCharges. Keeping them added
# no accuracy (CV ROC-AUC 0.846 vs 0.845) but made the explanations contradict each other.
NUMERIC_COLS = ["tenure", "SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS

# Readable names for each input, used in charts and explanations
LABELS = {
    "tenure": "Tenure", "SeniorCitizen": "Senior citizen", "gender": "Gender",
    "Partner": "Partner", "Dependents": "Dependents", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
}

# One palette for the app and every chart
INK, MUTED, BORDER, GRID = "#0F172A", "#64748B", "#E2E8F0", "#EEF2F6"
BLUE, GREEN, AMBER, RED, GREY = "#2563EB", "#16A34A", "#D97706", "#DC2626", "#94A3B8"


def chart_style():
    """Apply the shared Matplotlib look (only the pipeline scripts need Matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": BORDER,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
    })
    return plt


def save_chart(plt, fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    saved {os.path.relpath(path, ROOT)}")
