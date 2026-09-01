# Credit Risk Model Validation Report

## 1. Objective
Assess a Logistic Regression credit-default model from a model-validation perspective and benchmark it against a Random Forest challenger.

## 2. Dataset
The project uses the original UCI Statlog German Credit Data. It contains 1,000 applicants and 20 input features. The target is good/bad credit risk; this project maps bad credit to `default_flag=1`.

## 3. Data Quality
The raw dataset is checked for missing values, duplicates, data types, class balance and numeric outliers. The UCI source reports no missing values. Outlier assessment is descriptive; model preprocessing is learned inside the pipeline.

## 4. Champion Model
Logistic Regression is used as the champion because it is interpretable and appropriate for a credit-scorecard-style baseline.

## 5. Performance
### Development sample
|             |      AUC |      KS |     Gini |   Precision |   Recall |   TN |   FP |   FN |   TP |
|:------------|---------:|--------:|---------:|------------:|---------:|-----:|-----:|-----:|-----:|
| development | 0.833088 | 0.52619 | 0.666176 |    0.543284 | 0.758333 |  407 |  153 |   58 |  182 |

### Holdout validation
|                    |      AUC |       KS |     Gini |   Precision |   Recall |   TN |   FP |   FN |   TP |
|:-------------------|---------:|---------:|---------:|------------:|---------:|-----:|-----:|-----:|-----:|
| holdout_validation | 0.805833 | 0.540476 | 0.611667 |     0.55814 |      0.8 |  102 |   38 |   12 |   48 |

## 6. Challenger
|                             |      AUC |       KS |     Gini |   Precision |   Recall |   TN |   FP |   FN |   TP |
|:----------------------------|---------:|---------:|---------:|------------:|---------:|-----:|-----:|-----:|-----:|
| Champion_LogisticRegression | 0.805833 | 0.540476 | 0.611667 |    0.55814  | 0.8      |  102 |   38 |   12 |   48 |
| Challenger_RandomForest     | 0.782976 | 0.461905 | 0.565952 |    0.518987 | 0.683333 |  102 |   38 |   19 |   41 |

## 7. Stability
Prediction-probability PSI = **0.0239**.

## 8. Validation Findings
| finding                | status        | evidence                                                                                        |
|:-----------------------|:--------------|:------------------------------------------------------------------------------------------------|
| Performance stability  | PASS          | Development vs validation AUC gap = 0.027                                                       |
| PSI stability          | PASS          | PSI = 0.024; thresholds are screening rules, not regulatory cutoffs                             |
| Data leakage           | REVIEWED      | Preprocessing is fitted inside sklearn pipelines using development data; validation is held out |
| Out-of-time validation | NOT PERFORMED | Dataset has no time/vintage field, so a true OOT test cannot be claimed                         |
| Back-testing           | NOT PERFORMED | No historical model vintages/realized outcomes over time are available                          |

## 9. Important Limitations
A true out-of-time validation and historical back-test are not possible because this public dataset does not contain application/vintage dates or historical model vintages. The holdout validation is therefore an out-of-sample check, not an OOT/back-testing claim.

## 10. Conclusion
The model should be assessed using both predictive performance and validation evidence. Any production use would require further monitoring, calibration, governance review, documentation, and validation on representative institution-specific data.