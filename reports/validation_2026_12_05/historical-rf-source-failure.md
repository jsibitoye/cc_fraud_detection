# Why the historical Random Forest missed the original-v3 fraud cohort

**5 December 2026** · Preserved synthetic v5 feature experiment · Random Forest without SMOTE

The fitted model reproduced the historical failure. At the recorded threshold of 0.80, it detected **0 of 2,536 fraud-labeled original-v3 transactions** and **9,475 of 9,964 original-v4 fraud-labeled transactions**. Within original v3, ROC-AUC was 0.497373 and average precision was 0.050757 against a fraud prevalence of 0.050784. The v3 score distributions for fraud-labeled and legitimate-labeled rows were nearly indistinguishable. The recorded threshold exposed this ranking failure.

## Original records and replay

The preserved merge equals the concatenation of original v5, original v4 and original v3 minus its last record, which was legitimate-labeled. Every distinct original-v5 row already exists in original v4. A one-to-one join from the original source files to all 499,985 canonical rows used amount, merchant, category, card type, location and normalized time. The join used neither the target label nor the generated transaction ID. The matched source and canonical labels agreed on every row. Both normalized risk fields also matched the original values divided by three.

The replay reconstructed the stratified train, validation and test rows and matched the ordered IDs and labels in both saved prediction files. The SHA-256-verified v5 Random Forest includes fitted amount engineering, imputation, frequency encoding and classifier state. Its stored sorted amount reference matched all 299,991 training amounts. The v5 test feature columns had zero missing values. Replay covered 99,997 validation and 99,997 test rows. The maximum absolute difference from the archived scores was `2.22e-16` on each split, and the default and 0.80 decisions agreed. The validation grid reproduced 0.80.

| Original source | Test rows | Fraud labels | TN | FP | FN | TP | Precision | Recall | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 49,937 | 2,536 | 47,401 | 0 | 2,536 | 0 | Undefined | 0.00% | 0.497373 | 0.050757 |
| v4 | 50,060 | 9,964 | 40,088 | 8 | 489 | 9,475 | 99.92% | 95.09% | 0.996731 | 0.991845 |
| Pooled | 99,997 | 12,500 | 87,489 | 8 | 3,025 | 9,475 | 99.92% | 75.80% | 0.931370 | 0.856137 |

Precision for original v3 is undefined because it had no alerts at 0.80. The machine-readable replay uses zero for precision and F1 when the precision denominator is zero. The score medians for original v3 were 0.267330 for fraud and 0.267404 for legitimate records. Its highest fraud score was 0.453712, below its highest legitimate score of 0.578516.

| Original source | Fraud F1 | False-positive rate | False-negative rate | Alerts per 1,000 | Brier score | Max observed recall at 1% FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 | 0.00000 | 0.00000% | 100.00% | 0.00 | 0.094431 | 0.95% |
| v4 | 0.97444 | 0.01995% | 4.91% | 189.43 | 0.015825 | 96.37% |
| Pooled | 0.86203 | 0.00914% | 24.20% | 94.83 | 0.055080 | 77.49% |

The observed recall limits describe the existing test score ranking. They use operating points observed in each test cohort. The validation-based threshold comparisons below assess the consequences of fixed policies on test.

## Mechanism inside the fitted model

The original sources used disjoint merchant vocabularies. All eight original-v3 merchant values encode between 0.061295 and 0.063265 in the fitted forest pipeline. All six original-v4 values encode between 0.071272 and 0.092039. The training-only frequency transformation therefore retained a perfectly separating source signal. **All 500 trees contain a merchant split whose cutoff separates the two source ranges.** A split may be reached on only some paths through a tree.

A paired probe changed only the encoded merchant field entering the fixed forest. It used a deterministic sample of 1,024 fraud-labeled and 1,024 legitimate-labeled rows per source and substituted each observed encoded merchant value from the other source. Original-v3 mean scores increased from 0.2647 to 0.7401 for fraud-labeled rows and from 0.2635 to 0.7375 for legitimate-labeled rows. At 0.80, 51.68% of fraud-labeled substitutions and 50.55% of legitimate-labeled substitutions alerted. In the reverse probe, replacing original-v4 merchant codes with original-v3 codes brought all probed examples below 0.80, including the 970 sampled fraud-labeled records that originally alerted. The probe isolates the fitted model's direct response to one encoded field, with all other model inputs fixed. Some substituted vectors combine features that never occur together in the source data.

The recovered original-v4 generator assigned the label before drawing class-conditioned amounts and other inputs. Its risk functions also use class-dependent rules. Original-v4 median amount was 31,327 for legitimate labels and 561,344.5 for fraud labels. Original v3 showed nearly equal medians, at 250,492 and 250,061 respectively. The [source audit](../../docs/research/provenance-v1/data-card.md) documents the original-v4 generator reproduction, class-conditioned risk rules and separate original-v3 evidence gaps.

Separate within-source probes permuted the risk pair jointly or the amount among the sampled rows. The frozen pipeline recomputed the affected fitted amount features and composite on each probe. Stored category and subcategory stayed fixed. On the original-v4 sample, ROC-AUC was 0.9964 with the original inputs, 0.9106 after permuting the two risks and 0.6706 after permuting amount. At 0.80, the original-v4 alert rate on sampled legitimate rows rose from zero to 38.38% and 43.65%, respectively. Original-v3 sample ROC-AUC remained near 0.50 in both probes. These interventions inspect model sensitivity and can break relationships among synthetic inputs. An ablation involving refitting would answer a separate question about performance with different feature sets.

The records establish source-specific learned behavior, class-conditioned original-v4 inputs, and failed ranking on original v3. Source membership and direct merchant sensitivity explain an important mechanism that supported the pooled performance. The original-v3 generator and label assignment remain unverified. This analysis cannot establish the original-v3 labeling rule, prove that label generation was random, or isolate what a newly trained model could learn after feature removal.

## Threshold and review-capacity consequences

Changing the global threshold enough to reach the first observed original-v3 fraud would raise pooled false alerts from 8 to 907 and add about 11.15 alerts per 1,000 transactions. It would catch one original-v3 fraud and flag 13 original-v3 legitimate rows. This is a retrospective workload calculation at a test-observed boundary.

At a threshold selected to keep the original-v3 validation false-positive rate at or below 1%, the original-v3 test partition would catch 25 of 2,536 frauds, with 494 false alerts. Applied globally, that threshold would produce 2,502 false alerts and 123.13 alerts per 1,000 transactions. The pooled validation 0.1% and 1% false-positive policies each catch zero original-v3 test frauds. A global capacity of 10,000 alerts leaves original-v3 recall at zero. With this capacity, three original-v3 transactions enter the queue and all three are legitimate-labeled. Capacity calculations share the remaining capacity uniformly among tied boundary scores.

These findings support keeping the historical model in synthetic replay and requiring source-specific ranking and workload criteria in any new model selection. Additional validation requires a source with documented labeling and feature provenance. The exposed historical test set provides descriptive diagnostics for this model.

## Reproduce

With the preserved project files and the historical Python environment, run the diagnostic from the repository root. It verifies the source and run inputs against the preservation manifest and binds the serialized estimator to its exact known SHA-256. The command emits aggregate JSON and performs no training.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_MAX_THREADS = '1'
.\.venv\Scripts\python.exe -B -W error scripts\diagnose_historical_rf_source_failure.py
```

The computations used Python 3.11.9, pandas 3.0.3, NumPy 2.4.6, scikit-learn 1.9.0 and Joblib 1.5.3. The preserved `results_standard_research_clean/v5/randomforest_model.joblib` digest is `44eb0f8a061f8b669c8d5598580b59d7fa6d073b66dd2ed73aa6ca5e80e241d9`. Use this replay only with the trusted project-produced artifact. [Random Forest prediction API](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
