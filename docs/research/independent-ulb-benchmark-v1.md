# Independent ULB payment fraud benchmark

Protocol v1 · December 5, 2026

## Question and scope

At the same hourly review capacity, compare a frozen CatBoost ranking trained on ULB/Worldline data with two benchmark controls. The controls are regularized logistic regression and a transparent highest-amount-first queue. Logistic regression is an established research comparator. Highest-amount-first adapts a simple amount rule to a fixed queue budget. The release contains eventual fraud labels and does not supply issuer rule decisions, alert queues or recorded investigation times. This is an independently sourced comparison of methods on the release schema. The existing project artifact requires different input semantics. [Handbook baseline models](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html) · [Handbook review-capacity metrics](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_4_PerformanceMetrics/TopKBased.html).

The source is the Machine Learning Group ULB/Worldline release on Kaggle, version 3. The release lists ODbL 1.0 for database rights and DbCL 1.0 for the contents. Use the official anonymous publicly available copy for local research under those terms. Retain the source digest and attribution, raw files, row-level predictions and model artifacts in the private evidence location. Commit only code, protocol and aggregate research results. [Source and attribution](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [Release metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

## Cohorts and permitted information

- Sort by elapsed seconds, breaking ties by source data-row index. Remove every row in an exact repeat of all released predictor fields before assigning roles. This label-blind rule applies uniformly to repeated and potentially contradictory rows. Retain elapsed-time ties within a single role. Use chronological cutoffs near 60%, 75% and 85% of the eligible row count to define fit, calibration, validation and evaluation. Assign the whole cutoff time block to the earlier role. Record actual boundaries and row counts.
- `V1`–`V28` and `Amount` are model features. Use `Time` only for ordering, availability cutoffs, and queue windows. The public release gives no stable card or merchant ID, original PCA fitting cohort or record-level label availability. Do not assume card-level independence or an operational decision clock from these fields.
- Use one simulated hour of label delay. In every development partition use only rows whose event time plus 3,600 seconds is at most the last elapsed second in that role. This is a declared sensitivity assumption for the methodology. Evaluation uses all eligible later-window events and the eventual recorded labels for retrospective comparison.
- Freeze model artifacts and the policy manifest after fit and calibration. Use validation only to check that both frozen models produce finite scores and the queue mechanics run. Report inadequate support when fit has fewer than 100 frauds or calibration or validation has fewer than 50. Do not move the boundaries after the support check. Require both classes in every development set. Zero-positive evaluation has undefined recall and is descriptive only. Local sequestration cannot erase the availability of the public benchmark to other researchers.

## Frozen ranking policies

| Policy | Score recipe |
| --- | --- |
| `catboost` | CPU CatBoostClassifier on the 29 inputs, 200 iterations, depth 5, learning rate 0.05, L2 leaf regularization 3, `Logloss`, seed 1702, one thread, no class weights, default remaining hyperparameters pinned to the captured runtime. No early stopping or hyperparameter search. |
| `logistic` | StandardScaler on fit rows only and L2 logistic regression with `C=1`, solver `lbfgs`, maximum 1,000 iterations, no class weights. |
| `amount` | Rank descending by the released transaction amount. This fixed rule needs no training or calibration. |

For each model fit a separate logistic sigmoid to its scalar margins on the calibration cohort only. Use `C=1000`, `lbfgs`, and at most 1,000 iterations. Require a finite, positive calibration slope before exposing the evaluation cohort. Both trained policies rank sigmoid-transformed scores and report a Brier score. A failed model, calibrator or source check halts the comparison. [Scikit-learn 1.9 logistic regression](https://scikit-learn.org/1.9/modules/generated/sklearn.linear_model.LogisticRegression.html) · [CatBoost 1.2.10 implementation](https://github.com/catboost/catboost/blob/v1.2.10/catboost/python-package/catboost/core.py).

## Investigator capacity and evidence

Primary capacity is **5 reviews per 1,000 transactions per elapsed-time hour**, rounded down within each fixed hour. Predeclared secondary rates are 1 and 10 per 1,000. A policy assigns its identical hourly allocation to the highest scores, ties broken by earlier elapsed time and then lower source data-row index. Empty capacity is zero and unused slots never carry across hours. Within each evaluated hour, the batch is ranked at the end of that hour. The result models scheduled triage with a population-level quota and cannot identify the counterfactual effect of intervention.

Report eligible rows and frauds, alerts, true and false alerts, missed fraud, fraud recall, precision, alerts per 1,000, average precision and the paired difference to each comparator. Report Brier scores for the two calibrated models. Treat this short evaluation as descriptive. Hourly blocks in a two-day public release cannot support a national generalization or a well-identified independent-block confidence interval. Do not monetize an alert, missed event or recorded transaction amount as avoided loss. [Handbook precision at k](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_4_PerformanceMetrics/TopKBased.html).

Save the fitted bytes, calibration coefficients, dependency versions, code revision, protocol digest, source digest and cohort metadata in a frozen manifest. Score the later-time rows without loading their labels. Verify the frozen manifest and exact archived score bytes before evaluating the eventual labels. Retain all tested controls and capacities in the final report.
