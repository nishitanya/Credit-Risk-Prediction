"""Part 3: independent validation, challenger model, stability and risk findings."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from config import DEV_FILE, VAL_FILE, MODEL_FILE, CHALLENGER_FILE, REPORT_DIR, IMAGE_DIR, MODEL_DIR
from data_loader import NUMERIC_COLS, CATEGORICAL_COLS
from model_utils import metric_dict, psi


def challenger_pipeline():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", numeric, NUMERIC_COLS), ("cat", categorical, CATEGORICAL_COLS)])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1)
    return Pipeline([("preprocess", prep), ("model", rf)])


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True); IMAGE_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(DEV_FILE); val = pd.read_csv(VAL_FILE)
    Xd, yd = dev[NUMERIC_COLS + CATEGORICAL_COLS], dev.default_flag
    Xv, yv = val[NUMERIC_COLS + CATEGORICAL_COLS], val.default_flag

    champion = joblib.load(MODEL_FILE)
    dev_prob = champion.predict_proba(Xd)[:,1]; val_prob = champion.predict_proba(Xv)[:,1]
    champ_dev = metric_dict(yd, dev_prob); champ_val = metric_dict(yv, val_prob)

    challenger = challenger_pipeline(); challenger.fit(Xd, yd)
    chall_val_prob = challenger.predict_proba(Xv)[:,1]
    chall_val = metric_dict(yv, chall_val_prob)
    joblib.dump(challenger, CHALLENGER_FILE)

    comparison = pd.DataFrame([champ_val, chall_val], index=["Champion_LogisticRegression", "Challenger_RandomForest"])
    comparison.to_csv(REPORT_DIR / "champion_vs_challenger.csv")
    pd.DataFrame([champ_dev, champ_val], index=["development", "holdout_validation"]).to_csv(REPORT_DIR / "champion_dev_vs_validation.csv")

    score_psi = psi(dev_prob, val_prob)
    pd.DataFrame({"metric": ["prediction_probability_PSI"], "value": [score_psi]}).to_csv(REPORT_DIR / "psi.csv", index=False)

    findings = []
    auc_gap = champ_dev["AUC"] - champ_val["AUC"]
    findings.append(["Performance stability", "PASS" if abs(auc_gap) < 0.10 else "REVIEW", f"Development vs validation AUC gap = {auc_gap:.3f}"])
    findings.append(["PSI stability", "PASS" if score_psi < 0.10 else ("REVIEW" if score_psi < 0.25 else "HIGH RISK"), f"PSI = {score_psi:.3f}; thresholds are screening rules, not regulatory cutoffs"])
    findings.append(["Data leakage", "REVIEWED", "Preprocessing is fitted inside sklearn pipelines using development data; validation is held out"])
    findings.append(["Out-of-time validation", "NOT PERFORMED", "Dataset has no time/vintage field, so a true OOT test cannot be claimed"])
    findings.append(["Back-testing", "NOT PERFORMED", "No historical model vintages/realized outcomes over time are available"])
    pd.DataFrame(findings, columns=["finding","status","evidence"]).to_csv(REPORT_DIR / "validation_findings.csv", index=False)

    print(comparison.round(4)); print(f"Prediction PSI: {score_psi:.4f}")

if __name__ == "__main__": main()
