"""Part 1: data loading, quality assessment, EDA and development/validation split."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from config import PROCESSED_DIR, IMAGE_DIR
from data_loader import load_raw_data, NUMERIC_COLS
from data_quality import quality_report, print_quality_summary


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw_data()
    print_quality_summary(df)
    quality_report(df, PROCESSED_DIR / "data_quality_report.csv")

    # Basic EDA
    plt.figure(figsize=(6, 4))
    counts = df["default_flag"].value_counts().sort_index()
    plt.bar([0, 1], counts.values)
    plt.xticks([0, 1], ["Good", "Bad"])
    plt.title("Credit Risk Target Distribution")
    plt.tight_layout(); plt.savefig(IMAGE_DIR / "target_distribution.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(df.loc[df.default_flag == 0, "credit_amount"], bins=30, alpha=0.6, label="Good")
    plt.hist(df.loc[df.default_flag == 1, "credit_amount"], bins=30, alpha=0.6, label="Bad")
    plt.legend()
    plt.title("Credit Amount by Default Flag")
    plt.tight_layout(); plt.savefig(IMAGE_DIR / "credit_amount_distribution.png", dpi=150); plt.close()

    # Keep the validation set untouched until model validation.
    dev, val = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["default_flag"]
    )
    dev.to_csv(PROCESSED_DIR / "development_sample.csv", index=False)
    val.to_csv(PROCESSED_DIR / "validation_sample.csv", index=False)
    df.to_csv(PROCESSED_DIR / "german_credit_cleaned.csv", index=False)

    # Outlier assessment is descriptive here; treatment is learned inside the model pipeline.
    outlier_rows = []
    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((df[col] < lo) | (df[col] > hi)).sum())
        outlier_rows.append([col, lo, hi, count, count / len(df)])
    pd.DataFrame(outlier_rows, columns=["feature","lower_bound","upper_bound","outlier_count","outlier_pct"]).to_csv(
        PROCESSED_DIR / "outlier_assessment.csv", index=False
    )
    print(f"Development: {len(dev)} rows | Validation: {len(val)} rows")
    print("Part 1 complete.")

if __name__ == "__main__": main()
