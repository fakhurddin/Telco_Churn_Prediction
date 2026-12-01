"""
Step 1: clean the raw data.

  - TotalCharges is blank for 11 brand-new customers (no bill yet), so those rows are removed.
  - Churn becomes 1 (left) or 0 (stayed).
  - customerID is dropped: it is a label, not something that explains churn.

Run from anywhere:  python src/data_cleaning.py
"""

import os
import sys

import pandas as pd

from config import CLEAN_PATH, RAW_PATH, ROOT, TARGET


def main():
    if not os.path.exists(RAW_PATH):
        sys.exit("Raw data not found. Download it from "
                 "https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
                 f"and save it as {os.path.relpath(RAW_PATH, ROOT)}")

    df = pd.read_csv(RAW_PATH)
    print(f"    loaded {len(df):,} customers, {df.shape[1]} columns")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    df = df[~blank].drop(columns=["customerID"]).reset_index(drop=True)
    print(f"    removed {int(blank.sum())} customers with no billing history -> {len(df):,} left")

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    if df.isna().any().any():
        sys.exit("Unexpected empty values remain. Check the raw file.")
    print(f"    churn rate {df[TARGET].mean():.1%} ({int(df[TARGET].sum()):,} customers left)")

    df.to_csv(CLEAN_PATH, index=False)
    print(f"    saved {os.path.relpath(CLEAN_PATH, ROOT)}")


if __name__ == "__main__":
    main()
