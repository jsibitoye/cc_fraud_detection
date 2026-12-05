# Model cards for the research evaluation

## Preserved historical v5 Random Forest

| Field | Recorded value |
| --- | --- |
| Purpose | Reproduction of the preserved synthetic feature and imbalance experiments |
| Artifact | `results_standard_research_clean/v5/randomforest_model.joblib` |
| SHA-256 | `44eb0f8a061f8b669c8d5598580b59d7fa6d073b66dd2ed73aa6ca5e80e241d9` |
| Training evidence | Original archived mixed synthetic source, 500 trees, fitted amount, category and frequency preprocessing, historical no-SMOTE run |
| Frozen historical policy | Fraud class `1`, validation-selected threshold 0.80, score at or above threshold |
| Reproduction | 99,997 validation and 99,997 test records, maximum absolute score difference `2.22e-16`, identical decisions |
| Principal limit | Strong source dependence. The held-out historical v3-origin subgroup had ROC-AUC 0.4974 and zero detected frauds at the recorded threshold. The historical test set is exposed. |

Use only the known, internally approved serialized artifact identified by the pinned hash. The trusted local verifier hashes the bytes before deserialization. The preservation inventory accounts for the remaining historical models without redistributing them. [Provenance](provenance-v1/data-card.md) · [Exact diagnostic](../../reports/validation_2026_12_05/historical-rf-source-failure.md).

## Preserved historical CatBoost compatibility artifact

The existing full-run `results_standard_research_clean/v3/catboost_model.joblib` is SHA-256 `2421b04c6bcbe24a0c0f8bda66b497df64f1009a8e079fc868c2c2f784e6a93c`. It supports exact replay of 99,997 saved predictions with the preserved feature semantics. The compatibility verifier compared model features and order, positive class, labels and scores. A corrected fitted-state wrapper was evaluated separately for missing-cell behavior. Precision of the replay supplies compatibility evidence for the identified files. [Verification record](../../reports/validation_2026_12_05/remediation-verification.md).

## Frozen ULB CatBoost policy

| Field | Recorded value |
| --- | --- |
| Purpose | Retrospective ranking of independently sourced, anonymized card payments for human investigation research |
| Eligible inputs | The verified original ULB PCA columns `V1`–`V28` and `Amount`. Use `Time` to form elapsed-hour windows. |
| Training and calibration | Chronological development partitions, CatBoost 1.2.10 CPU classifier, 200 iterations, depth 5, seed 1702. Sigmoid calibration on the dedicated calibration partition. |
| Decision rule | Five reviews per 1,000 eligible rows per elapsed hour, rounded down. Descending calibrated score, then earlier time, then source row index. |
| Manifest SHA-256 | `08e73250b6e05a50ce0d91e8950f1fc0a66795be88134e09be6a618f04c75e61` |
| Native model SHA-256 | `24f8fd9da3ed556ef95de73bb687dcc8fdfb6eb42997d6960137aef1de770ff8` |
| Calibration and comparison-parameter SHA-256 | `1b5ab0864e633d7ffb02845b3612c8e5d1e28f35de1466d60acca28bedc399e6` |
| Recorded primary evaluation | 42 detected fraud labels among 52 at 209 reviews across six later-time windows. Logistic regression found 40; amount ranking found one. |
| Limits | A two-day 2013 release with anonymous inputs, eventual labels and no issuer decisions. Calibration and validation fell below the prespecified fraud-count minimum. |

The original manifest has no fixed-score classification threshold. It defines an hourly ranking policy that allocates whole review slots. Any standalone score cutoff needs its own policy ID, validation evidence and definition. Researchers with authorized access can verify and replay the preserved native bytes, or fit a fresh benchmark using the frozen protocol. The latter creates its own artifact commitment. [Data and protocol](independent-ulb-benchmark-v1.md) · [Benchmark report](../../reports/independent_ulb_2026_12_05/evaluation.md).
