"""Part 2: Logistic Regression champion model."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import DEV_FILE, MODEL_FILE, REPORT_DIR, IMAGE_DIR, MODEL_DIR
from data_loader import NUMERIC_COLS, CATEGORICAL_COLS
from model_utils import metric_dict


def build_pipeline():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, NUMERIC_COLS), ("cat", categorical, CATEGORICAL_COLS)])
    return Pipeline([("preprocess", prep), ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))])


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True); IMAGE_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DEV_FILE)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]; y = df["default_flag"]
    model = build_pipeline(); model.fit(X, y)
    prob = model.predict_proba(X)[:, 1]
    metrics = metric_dict(y, prob)
    pd.DataFrame([metrics]).to_csv(REPORT_DIR / "champion_development_metrics.csv", index=False)
    pd.DataFrame({"actual_default": y, "predicted_probability": prob, "predicted_default": (prob >= .5).astype(int)}).to_csv(REPORT_DIR / "champion_development_predictions.csv", index=False)
    joblib.dump(model, MODEL_FILE)

    # Export interpretable Logistic Regression coefficients for review.
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["model"].coef_[0]
    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df.sort_values("abs_coefficient", ascending=False).to_csv(REPORT_DIR / "logistic_coefficients.csv", index=False)

    print("Champion development metrics:")
    for k, v in metrics.items(): print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("Saved:", MODEL_FILE)

if __name__ == "__main__": main()
