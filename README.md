# Credit Risk Model Development & Validation

A compact credit-risk machine learning project designed from a **model validation / model risk management** perspective.

## Business objective
Estimate the probability that a credit applicant is a bad credit risk and independently assess whether the model is reliable on unseen data. The project uses Logistic Regression as the champion model and Random Forest as a challenger.

## Why this project fits Model Risk Management
The workflow covers:
- data quality and sampling checks
- missing-value and outlier assessment
- interpretable Logistic Regression
- ROC-AUC, KS, Gini, precision and recall
- out-of-sample validation
- champion vs challenger benchmarking
- population stability (PSI) screening
- leakage and overfitting checks
- model-risk findings, limitations and recommendations
- simple SQL credit-risk analysis

## Dataset
**Statlog (German Credit Data), UCI Machine Learning Repository**, donated by Hans Hofmann (1994). UCI reports 1,000 instances and 20 features, with categorical and integer variables and no missing values. The original file is `german.data`. UCI also provides a cost matrix for the good/bad classification. Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The raw UCI files are included in `data/raw/` for reproducibility. No synthetic data is used anywhere in this repository.

## Target
UCI target coding is 1 = good credit risk and 2 = bad credit risk. This project creates `default_flag`:
- 0 = good credit risk
- 1 = bad credit risk

## Repository
```text
credit-risk-model/
├── data/raw/                 # Original UCI data + documentation
├── data/processed/           # Generated clean/development/validation files
├── images/                   # EDA outputs
├── models/                   # Saved champion/challenger pipelines
├── reports/                  # Metrics, findings, SQL outputs, validation report
├── sql/credit_analysis.sql
├── src/
│   ├── data_loader.py
│   ├── data_quality.py
│   ├── part1_data_preparation.py
│   ├── model_utils.py
│   ├── model_development.py
│   ├── validation.py
│   ├── sql_analysis.py
│   ├── build_report.py
│   └── run_all.py
├── requirements.txt
└── README.md
```

## Methodology
1. Load the original UCI dataset.
2. Check data quality, duplicates, missing values, target balance and outliers.
3. Create a stratified 80/20 development/holdout split.
4. Fit preprocessing only through sklearn pipelines on development data.
5. Train Logistic Regression as champion.
6. Evaluate development performance and then validate on the untouched holdout sample.
7. Train Random Forest as challenger using development data only.
8. Compare validation performance.
9. Calculate PSI between development and validation predicted-probability distributions as a simple stability screen.
10. Document model-risk findings and limitations.

## Important validation limitation
This dataset has no application/vintage date and no historical model versions. Therefore this project **does not claim true out-of-time validation or historical back-testing**. The holdout evaluation is an out-of-sample validation check. In a real bank, OOT validation and back-testing would require time-based samples and realized outcomes.

## Run
```bash
pip install -r requirements.txt
python src/run_all.py
```

Or run stages individually:
```bash
python src/part1_data_preparation.py
python src/model_development.py
python src/validation.py
python src/sql_analysis.py
python src/build_report.py
```

## Interview framing
The key story is:

**Build a simple credit model → validate it independently → assess performance and stability → benchmark a challenger → identify model risks and limitations.**

This is intentionally a small, explainable project rather than a complex ML competition solution.

## Disclaimer
This is an educational project using a historical public dataset. It is not a production credit decisioning system and should not be used for real lending decisions.
