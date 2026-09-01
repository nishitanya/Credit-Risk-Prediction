from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGE_DIR = ROOT / "images"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

RAW_FILE = RAW_DIR / "german.data"
CLEAN_FILE = PROCESSED_DIR / "german_credit_cleaned.csv"
DEV_FILE = PROCESSED_DIR / "development_sample.csv"
VAL_FILE = PROCESSED_DIR / "validation_sample.csv"
MODEL_FILE = MODEL_DIR / "logistic_regression_pipeline.joblib"
CHALLENGER_FILE = MODEL_DIR / "random_forest_pipeline.joblib"
