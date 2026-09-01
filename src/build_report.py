"""Create a concise validation report from generated results."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import pandas as pd
from config import REPORT_DIR

def main():
    devval = pd.read_csv(REPORT_DIR / "champion_dev_vs_validation.csv", index_col=0)
    comp = pd.read_csv(REPORT_DIR / "champion_vs_challenger.csv", index_col=0)
    psi = pd.read_csv(REPORT_DIR / "psi.csv")
    findings = pd.read_csv(REPORT_DIR / "validation_findings.csv")
    lines = [
        "# Credit Risk Model Validation Report", "",
        "## 1. Objective", "Assess a Logistic Regression credit-default model from a model-validation perspective and benchmark it against a Random Forest challenger.", "",
        "## 2. Dataset", "The project uses the original UCI Statlog German Credit Data. It contains 1,000 applicants and 20 input features. The target is good/bad credit risk; this project maps bad credit to `default_flag=1`.", "",
        "## 3. Data Quality", "The raw dataset is checked for missing values, duplicates, data types, class balance and numeric outliers. The UCI source reports no missing values. Outlier assessment is descriptive; model preprocessing is learned inside the pipeline.", "",
        "## 4. Champion Model", "Logistic Regression is used as the champion because it is interpretable and appropriate for a credit-scorecard-style baseline.", "",
        "## 5. Performance", "### Development sample", devval.loc[["development"]].to_markdown(), "", "### Holdout validation", devval.loc[["holdout_validation"]].to_markdown(), "",
        "## 6. Challenger", comp.to_markdown(index=True), "",
        f"## 7. Stability\nPrediction-probability PSI = **{psi.loc[0,'value']:.4f}**.", "",
        "## 8. Validation Findings", findings.to_markdown(index=False), "",
        "## 9. Important Limitations", "A true out-of-time validation and historical back-test are not possible because this public dataset does not contain application/vintage dates or historical model vintages. The holdout validation is therefore an out-of-sample check, not an OOT/back-testing claim.", "",
        "## 10. Conclusion", "The model should be assessed using both predictive performance and validation evidence. Any production use would require further monitoring, calibration, governance review, documentation, and validation on representative institution-specific data."
    ]
    (REPORT_DIR / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Validation report created.")
if __name__ == "__main__": main()
