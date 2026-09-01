"""Load the original UCI Statlog German Credit dataset.

No synthetic fallback is used. If the raw file is missing, the script stops.
"""
import pandas as pd
from config import RAW_FILE

COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing", "existing_credits",
    "job", "num_dependents", "telephone", "foreign_worker", "target"
]

NUMERIC_COLS = [
    "duration_months", "credit_amount", "installment_rate", "residence_since",
    "age", "existing_credits", "num_dependents"
]

CATEGORICAL_COLS = [c for c in COLUMNS if c not in NUMERIC_COLS + ["target"]]


def load_raw_data() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Missing real UCI dataset: {RAW_FILE}")
    df = pd.read_csv(RAW_FILE, sep=r"\s+", header=None, names=COLUMNS)
    if len(df) != 1000:
        raise ValueError(f"Expected 1000 rows in UCI German Credit data; found {len(df)}")
    # UCI coding: 1 = good credit risk, 2 = bad credit risk.
    df["default_flag"] = (df["target"] == 2).astype(int)
    df.drop(columns="target", inplace=True)
    return df
