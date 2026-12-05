# Historical fraud detection results reproduced from saved predictions

**5 December 2026** · Baseline `c8de58f03753418936eaef76bb43bf24f27dd02c`

The preserved v5 Random Forest without SMOTE achieved a fraud-class F1 of **0.8620297503** on its historical synthetic test partition. Recalculation from the retained validation and test prediction files reproduced its 0.80 operating threshold, precision, recall and confusion matrix. The test partition informed earlier comparisons and is an exposed historical evaluation set.

## Reproduction scope

The replay covered 50 configurations across five feature versions, five model families and two resampling setups. It checked 100 saved prediction files, 50 threshold records, 50 validation threshold grids and both per-version representative summaries against the preservation manifest. Each grid had 81 cutoffs from 0.10 to 0.90. The replay selected each threshold by validation F1, then recall, precision and accuracy, and evaluated the chosen cutoff on test using `score >= threshold`. Within each version and setup, the historical threshold summary selected its representative by validation F1, then precision, recall and accuracy.

The retained full-run summaries report 299,991 training rows, 99,997 validation rows and 99,997 test rows. Every prediction file had 99,997 unique transaction IDs and 12,500 fraud labels. IDs, labels and order agreed across configurations for each split, and validation and test shared zero transaction IDs. Transaction IDs establish row-level separation for these files. Dependence among synthetic observations requires separate provenance evidence.

The older 250,000- and 350,000-row runs, the contaminated lineage and the reduced smoke runs were excluded from the numerical comparisons below. The original experiment outputs were preserved.

## v5 Random Forest without SMOTE

| Split and operating point | Fraud precision | Fraud recall | Fraud F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation at 0.80 | 0.9994742929 | 0.76048 | 0.8637499432 | 87,492 | 5 | 2,994 | 9,506 |
| Test at 0.80 | 0.9991563851 | 0.75800 | 0.8620297503 | 87,489 | 8 | 3,025 | 9,475 |
| Test with saved default decisions | 0.9417798183 | 0.77128 | 0.8480450367 | 86,901 | 596 | 2,859 | 9,641 |

On this test partition, the 0.80 cutoff yielded 94.83 alerts per 1,000 transactions, a false-positive rate of 0.00914% and a false-negative rate of 24.20%. The retained scores produced average precision of 0.856137, ROC-AUC of 0.931370 and a Brier score of 0.055080. Expected calibration error was 0.123533 across ten equal-width score bins. Recall reached 0.76248 at or below a 0.1% false-positive rate and 0.77488 at or below 1%, using observed operating points. The historical scores had no established calibration procedure. The Brier score and calibration error describe these saved scores on this synthetic test partition.

The v5 result had the highest test F1 among the ten representatives selected by validation within each version and setup. Across all 50 configurations, the largest observed test F1 was 0.8621770129 for v4 Random Forest with SMOTE at 0.48. The gap from the v5 headline was 0.0001472626. The test partition was already exposed, and this difference has no associated uncertainty estimate.

## Matched SMOTE comparison

Across the 25 matched model-family and feature-version pairs, SMOTE had higher test F1 in all 25 pairs with the saved default decisions. Its mean paired F1 difference was +0.024062. With each configuration's validation-selected cutoff, SMOTE had higher test F1 in 12 of 25 pairs and its mean paired difference was +0.000173. These are descriptive comparisons on the same synthetic rows. The pairs also share data across feature versions and models. A predeclared, paired comparison on eligible independent data is needed to estimate how the pattern generalizes.

## Artifact preservation and verification

The preservation manifest specifies 2,723 files totaling 8,553,930,848 bytes. The working and recovery manifest copies have identical SHA-256 digests. The Git bundle matched its manifest SHA-256 and verified as a complete history for the baseline revision. The recovery copy is on the same disk as the working project.

The project and recovery copy each contain 66 serialized model files, representing 64 distinct SHA-256 values across both trees. All 132 physical files matched the corresponding preservation-manifest hashes. Each tree has ten full-run default model selections, twelve reduced-run models and 44 earlier or archived models. Seven of the ten validation-selected tuned representatives lack a corresponding saved fitted estimator. Their prediction files support metric reproduction.

The accepted November 2026 engineering record separately documents a complete 99,997-row v3 CatBoost no-SMOTE replay against an existing hash-verified model, with zero probability and label differences against the retained prediction file. That record used a reconstructed preprocessing state for a compatibility check. The December prediction-only replay uses saved CSV scores and performs no model loading or fitting. Captured artifact hashes establish file identity at preservation. Training revisions and exact training dependency versions require separate evidence.

## Reproduce the calculations

Run the following in the repository with the existing historical environment or an equivalently pinned environment containing Python 3.11.9, NumPy 2.4.6, pandas 3.0.3 and scikit-learn 1.9.0. The program reads the preserved files and writes a JSON report to standard output.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B scripts\reproduce_historical_predictions.py
```

The primary v5 evidence files are relative to the repository.

| File | SHA-256 |
| --- | --- |
| `results_standard_research_clean/v5/RandomForest_validation_predictions.csv` | `745e31a24f1266c7d3279646d5a4c3525a185cbf1edcc05ca48f2a1c6f10c0d5` |
| `results_standard_research_clean/v5/RandomForest_test_predictions.csv` | `bac752e2d6dbc8c60d4b88517d8730a137d41bb0980c9ebb440e5cc14caaa0fc` |
| `results_threshold_research_clean_no_smote/v5/RandomForest/best_threshold.json` | `414cadbd5816e9d3b72ea94f5e2d9f97033c6c99cf703d5b8ed5ef33fdbf3ef1` |

Average precision is the non-interpolated precision-recall summary used in the historical `pr_auc` column. The replay additionally reports the expected precision at a global investigation capacity of 1,000 transactions, sharing any leftover capacity uniformly across equal scores at the cutoff. Authentic day and card identifiers would be required for daily and card-level capacity metrics. [scikit-learn average precision](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.average_precision_score.html), [scikit-learn ROC-AUC](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.roc_auc_score.html), [scikit-learn Brier score](https://scikit-learn.org/1.9/modules/generated/sklearn.metrics.brier_score_loss.html)
