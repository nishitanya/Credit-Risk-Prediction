# Interview Guide — Credit Risk Model Development & Validation

## 60-second project explanation
I used the UCI Statlog German Credit dataset to build a simple credit-risk model and evaluate it from a model-validation perspective. I first checked data quality, class balance, duplicates and numeric outliers, then created a stratified development/holdout split. I used Logistic Regression as the champion because it is interpretable and suitable as a scorecard-style baseline. I evaluated AUC, KS, Gini, precision and recall, then validated the model on the untouched holdout sample. I also built a Random Forest challenger and compared it with the champion. Finally, I used PSI as a simple stability screen and documented limitations such as the inability to perform true out-of-time validation or historical back-testing with this dataset.

## Know these concepts
- **AUC:** probability that a randomly selected bad case receives a higher risk score than a randomly selected good case.
- **KS:** maximum separation between cumulative bad and good distributions; larger generally means better discrimination.
- **Gini:** `2*AUC - 1` for this binary ranking setup.
- **Precision:** among predicted bad cases, how many are actually bad.
- **Recall:** among actual bad cases, how many the model catches.
- **PSI:** compares two distributions; here it screens whether predicted-risk distributions differ between development and holdout samples.
- **Leakage:** information unavailable at prediction time accidentally entering the model.
- **Overfitting:** strong development performance that does not generalize to unseen data.
- **Champion:** primary model being assessed.
- **Challenger:** alternate model used for benchmark comparison.

## Why Logistic Regression?
It is interpretable, stable and easy to explain. Credit-risk scorecards commonly value transparency because risk decisions need governance and challengeability.

## Why Random Forest?
It provides a simple nonlinear benchmark. If it materially outperformed Logistic Regression, that would be a reason to investigate whether the extra complexity is justified.

## What the results say
- Champion holdout AUC: **0.806**
- Champion holdout KS: **0.540**
- Champion holdout Gini: **0.612**
- Champion holdout recall: **0.800**
- Challenger holdout AUC: **0.797**
- Prediction PSI: **0.024**

The champion slightly outperformed the challenger on AUC, KS and Gini, while the challenger had slightly higher precision. This does not prove the champion is universally better; model choice also depends on calibration, stability, interpretability, business costs and governance requirements.

## What we cannot claim
This dataset has no application/vintage date and no historical model versions. Therefore we cannot honestly claim true out-of-time validation or historical back-testing. We can claim **holdout/out-of-sample validation**.

## Important business point
UCI provides a cost matrix where predicting a bad-risk applicant as good is more costly than predicting a good-risk applicant as bad. This project does not optimize the threshold against that cost matrix. In a real lending environment, the decision threshold should be selected using business loss/cost, risk appetite and governance requirements.
