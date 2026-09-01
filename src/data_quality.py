import pandas as pd
from pathlib import Path


def quality_report(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "unique_count": df.nunique(),
    })
    report.to_csv(output_path)
    return report


def print_quality_summary(df: pd.DataFrame) -> None:
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]:,}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Missing cells: {int(df.isna().sum().sum())}")
    print(f"Bad-credit rate: {df['default_flag'].mean():.2%}")
