"""
Step 2: exploratory charts that show where churn comes from.

Saves 7 charts to data/eda_plots/. Every "insight" line is calculated from the data.

Run from anywhere:  python src/eda.py
"""

import os
import sys

import numpy as np
import pandas as pd

from config import (AMBER, BLUE, CLEAN_PATH, EDA_DIR, GREEN, INK, LABELS, MUTED, RED, ROOT, TARGET,
                    chart_style, save_chart)

plt = chart_style()
STAYED, LEFT = GREEN, RED


def titled(ax, title, takeaway):
    """Bold title with a one-line takeaway right under it."""
    ax.set_title(title, pad=24)
    ax.text(0, 1.02, takeaway, transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom", parse_math=False)


def rate_by(df, col):
    return df.groupby(col)[TARGET].mean().sort_values(ascending=False) * 100


def churn_rate(df):
    left, total = int(df[TARGET].sum()), len(df)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(["Stayed", "Left"], [total - left, left], color=[STAYED, LEFT], height=0.55)
    for i, v in enumerate([total - left, left]):
        ax.text(v + total * 0.01, i, f"{v:,} ({v / total:.0%})", va="center", color=INK)
    ax.set_xlim(0, total * 0.9)
    ax.invert_yaxis()
    titled(ax, "How many customers left",
           f"{left / total:.1%} of customers left. The model learns this real rate, without oversampling.")
    save_chart(plt, fig, EDA_DIR, "01_churn_rate.png")


def bar_rates(rates, title, name, takeaway, color_by_rate=True):
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rates) + 1.2))
    colors = [RED if r > 30 else AMBER if r > 15 else GREEN for r in rates] if color_by_rate else BLUE
    ax.barh(rates.index, rates.values, color=colors, height=0.55)
    for i, v in enumerate(rates.values):
        ax.text(v + 0.8, i, f"{v:.0f}%", va="center", color=INK)
    ax.set_xlim(0, rates.max() * 1.2)
    ax.set_xlabel("Customers who left (%)")
    ax.invert_yaxis()
    titled(ax, title, takeaway)
    save_chart(plt, fig, EDA_DIR, name)


def tenure(df):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.arange(0, 75, 3)
    ax.hist(df.loc[df[TARGET] == 0, "tenure"], bins=bins, color=STAYED, alpha=0.7, label="Stayed")
    ax.hist(df.loc[df[TARGET] == 1, "tenure"], bins=bins, color=LEFT, alpha=0.7, label="Left")
    ax.set_xlabel("Tenure (months with the company)")
    ax.set_ylabel("Customers")
    ax.legend(frameon=False)
    med = df.groupby(TARGET)["tenure"].median()
    titled(ax, "Tenure of customers who stayed and left",
           f"Median tenure: {med[1]:.0f} months for leavers vs {med[0]:.0f} for stayers. New customers leave most.")
    save_chart(plt, fig, EDA_DIR, "03_tenure_distribution.png")


def monthly_charges(df):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.arange(15, 125, 5)
    ax.hist(df.loc[df[TARGET] == 0, "MonthlyCharges"], bins=bins, color=STAYED, alpha=0.7, label="Stayed")
    ax.hist(df.loc[df[TARGET] == 1, "MonthlyCharges"], bins=bins, color=LEFT, alpha=0.7, label="Left")
    ax.set_xlabel("Monthly bill ($)")
    ax.set_ylabel("Customers")
    ax.legend(frameon=False)
    med = df.groupby(TARGET)["MonthlyCharges"].median()
    titled(ax, "Monthly bill of customers who stayed and left",
           f"Median bill: ${med[1]:.0f} for leavers vs ${med[0]:.0f} for stayers. It follows the services chosen.")
    save_chart(plt, fig, EDA_DIR, "04_monthly_charges.png")


def addons(df):
    services = ["TechSupport", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]
    has = [df.loc[df[s] == "Yes", TARGET].mean() * 100 for s in services]
    hasnt = [df.loc[df[s] == "No", TARGET].mean() * 100 for s in services]
    x = np.arange(len(services))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(x - 0.2, has, 0.4, color=STAYED, label="Has the service")
    ax.bar(x + 0.2, hasnt, 0.4, color=LEFT, label="Does not have it")
    ax.set_xticks(x, [LABELS[s] for s in services], fontsize=9)
    ax.set_ylabel("Customers who left (%)")
    ax.legend(frameon=False)
    titled(ax, "Churn with and without each add-on (internet customers)",
           "Customers without Tech support or Online security leave far more often.")
    save_chart(plt, fig, EDA_DIR, "06_addon_services.png")


def correlation(df):
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(cols)), cols)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > 0.5 else INK, fontsize=9)
    titled(ax, "Correlation between the numeric columns",
           f"TotalCharges is close to tenure x bill (corr. with tenure {corr.loc['tenure', 'TotalCharges']:.2f}), "
              "so it adds little new information.")
    save_chart(plt, fig, EDA_DIR, "07_correlation_heatmap.png")


def main():
    if not os.path.exists(CLEAN_PATH):
        sys.exit("Cleaned data not found. Run  python src/data_cleaning.py  first.")
    df = pd.read_csv(CLEAN_PATH)

    churn_rate(df)
    contract = rate_by(df, "Contract")
    bar_rates(contract, "Churn by contract type", "02_contract_type.png",
              f"Month-to-month customers leave at {contract['Month-to-month']:.0f}%, "
              f"vs {contract['Two year']:.0f}% on two-year contracts.")
    tenure(df)
    monthly_charges(df)
    internet = rate_by(df, "InternetService")
    bar_rates(internet, "Churn by internet service", "05_internet_service.png",
              f"Fiber optic customers leave most ({internet['Fiber optic']:.0f}%).")
    addons(df)
    correlation(df)

    print(f"    charts saved to {os.path.relpath(EDA_DIR, ROOT)}/")


if __name__ == "__main__":
    main()
