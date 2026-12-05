# Transaction fraud detection on a mixed synthetic dataset

## Historical results and source dependence

The study compared five model families across five feature versions and two historical imbalance-handling recipes on 499,985 synthetic transactions. The dataset contained 62,500 fraud labels and 437,485 legitimate labels. The historical split assigned 299,991 rows to training and 99,997 each to validation and testing. Each model's decision threshold was selected on validation predictions. Comparisons of selected configurations subsequently used the test results. The historical test set therefore supports retrospective comparisons for this study.

Replay of the original prediction files reproduced the v5 Random Forest operating point without SMOTE. Its validation-selected threshold was 0.80. On the historical test partition it yielded precision of 0.999156, recall of 0.758000, and fraud-class F1 of 0.862030, with 87,489 true negatives, 8 false positives, 3,025 false negatives, and 9,475 true positives. Its F1 was the highest among the ten validation-selected feature-version and recipe representatives. Across all 50 configurations, the highest observed test F1 was 0.862177 for v4 Random Forest with SMOTE. Establishing a performance advantage would require a separate comparison with uncertainty estimates. [Historical result reproduction](../../reports/validation_2026_12_05/historical-reproduction.md).

The master dataset combines two synthetic source populations. The recovered original v4 generator assigns the fraud class before drawing transaction attributes. It uses class-dependent generation rules for amount, merchant, category, card type, merchant risk and card risk. An exact in-memory replay matched the original v4 source. After deduplication and normalization, this source accounts for 249,986 rows and 50,000 of the 62,500 fraud labels in the master. The original v3 generator and label rule remain unresolved. [Dataset provenance](../../docs/research/provenance-v1/data-card.md) and [feature provenance](../../docs/research/provenance-v1/feature-provenance-register.md).

The combined result masks a large source difference. All 9,475 true positives at the reported threshold came from the recovered v4 generator source. The rule flagged none of the 49,937 v3-origin test rows, including 2,536 fraud-labeled rows. These figures use the same saved model scores and threshold applied to the two identified source subsets of the historical test set.

| Historical source | Test rows | True negatives | False positives | False negatives | True positives | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original v3 | 49,937 | 47,401 | 0 | 2,536 | 0 | 0.497373 |
| Recovered original v4 | 50,060 | 40,088 | 8 | 489 | 9,475 | 0.996731 |
| Combined | 99,997 | 87,489 | 8 | 3,025 | 9,475 | 0.931370 |

This source-stratified comparison describes performance on previously inspected synthetic rows. Estimating feature-specific effects requires controlled ablations. Because the generator conditions basic transaction fields as well as risk indicators on the assigned class, the study needs independently collected, authorized data with compatible feature availability and outcome definitions to assess generalization.

## Imbalance treatment and decision thresholds

At default decision rules, the historical SMOTE recipe had higher fraud F1 in all 25 matched model-family and feature-version pairs, with a mean difference of approximately 0.02406. With thresholds selected on validation, the historical SMOTE recipe had higher F1 in 12 of the 25 pairs, with a mean difference of approximately 0.00017. The recipe without SMOTE used class weighting. Weighting and aspects of preprocessing differed between the historical recipes. The smaller observed difference motivates a controlled comparison with matched preprocessing, separate unweighted and weighted controls, and feature ablations that remove explicit synthetic risk inputs. [Evaluation protocol](../../docs/research/evaluation-protocol-v1.md).

An independent benchmark with a different schema can test whether the method transfers after training an appropriate model for that schema. Validation of an unchanged model requires new records with the same documented feature semantics and an evaluation performed after the model, calibration procedure and decision thresholds have been frozen. Independent benchmark and operational outcomes remain prospective. [Benchmark design](../../docs/research/external-benchmarks-v1.md).
