# Independent payment fraud benchmark at fixed review capacity

December 5, 2026 · ULB/Worldline public release, version 3

The frozen CatBoost policy identified **42 of 52** labeled fraud transactions at the primary capacity of **209 reviews**. Logistic regression identified **40**, and the amount-first rule identified **1**, with the same 209 reviews each. This retrospective run used the final 42,439 transactions from a chronological split of the public anonymized European card release.

## Primary comparison

Each elapsed-time hour assigned up to 5 reviews per 1,000 transactions, rounded down. The realized rate was 4.925 per 1,000. Each policy filled the same slots after the hour closed.

| Ranking policy | Reviews | Fraud found | False alerts | Fraud missed | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 209 | 42 | 167 | 10 | 80.77% | 20.10% |
| Logistic regression | 209 | 40 | 169 | 12 | 76.92% | 19.14% |
| Amount first | 209 | 1 | 208 | 51 | 1.92% | 0.48% |

CatBoost found two additional fraud transactions and generated two fewer false alerts than logistic regression, a recall difference of 3.85 percentage points. The two queues shared 97 of their 209 alerts. The benchmark measures review counts. The release gives no handling times, issuer decisions, or counterfactual outcomes.

## Review capacity sensitivity

| Hourly reviews per 1,000 | Reviews per policy | CatBoost fraud found | Logistic fraud found | Amount-first fraud found |
| --- | ---: | ---: | ---: | ---: |
| 1 | 39 | 28 | 25 | 0 |
| 5 | 209 | 42 | 40 | 1 |
| 10 | 422 | 42 | 42 | 2 |

Across the full later-time cohort, average precision was 0.7452 for CatBoost, 0.6377 for logistic regression, and 0.0017 for amount first. Brier scores were 0.000412 and 0.000683 for the calibrated CatBoost and logistic scores, respectively.

## Exact predictor overlap sensitivity

Before opening the final labels, a separate check found that 1,151 final rows shared all 29 model inputs with a matured development row at a different elapsed time. Of these, 344 matched the fit cohort. Excluding all 1,151 matched rows left 41,288 transactions and all 52 fraud labels. At the same quota rate, the filtered comparison allocated 203 reviews to each policy. CatBoost again found 42, logistic regression found 40, and amount first found 1. This check addresses exact predictor overlap. Anonymization prevents identifying repeated cardholders or dependency among other observations.

## What the evidence supports

The primary benchmark used a roughly six-hour later window from a two-day 2013 data release. After the one-hour simulated label-maturity filter, calibration and validation had 33 and 25 fraud transactions, below the protocol's minimum of 50 each. The predeclared analysis therefore treats the results as descriptive. Six hourly review windows also fell below the minimum of 24 for block-resampled uncertainty intervals. The comparison supports a reproducible test of workload and detection at a fixed quota. A similar comparison against deployed controls would require authorized issuer decisions, mature outcomes and more independent time windows.

The candidate was trained specifically on the released PCA-based schema. The project's earlier synthetic-data artifact uses different features, so the previous artifact's effectiveness remains an open question. The comparison uses reproducible benchmark controls. The public dataset contains no records identifying which controls an issuer actually applied. The hourly review rule ranks completed batches retrospectively and evaluates the eventual released fraud labels. [Frozen benchmark protocol](../../docs/research/independent-ulb-benchmark-v1.md).

## Source and reproduction

Contains information from *Credit Card Fraud Detection*, made available by the Machine Learning Group at Université libre de Bruxelles in collaboration with Worldline. The database is available under ODbL 1.0 and the contents under DbCL 1.0. The CSV SHA-256 is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. This result records aggregates. The research run stores the CSV, fitted models and row-level scoring artifacts separately. [Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [Official metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

- Core protocol and code before labels `cd9905c43c9053745f926bdb0f361c18f8a8aa11`.
- Frozen policy SHA-256 `08e73250b6e05a50ce0d91e8950f1fc0a66795be88134e09be6a618f04c75e61`.
- Final scores SHA-256 `5de148f36e0cce20904325fc2932df81c1cc6942222b793dca1d749ffe46c034`.
- Pre-label overlap mask SHA-256 `5a50bc46d349a5d0f526d3f679010873b87f57ccb0b1ab566d32cbb244b212e8`.
- Primary results SHA-256 `dedffc4cd2788b18e30afa9b2d0b6a9c59006ebb834000adb15c113d8c08ca56`. [Primary aggregate results](benchmark-result.json).
- Sensitivity results SHA-256 `e3126e0afec8f4ae4e66246c86e51c7c56fc3dbf4ea53eecf2028b8e82e3bc57`. [Sensitivity aggregates](overlap-sensitivity-result.json) · [Pre-label sensitivity protocol](overlap-sensitivity-plan.md).

To repeat the analysis, use a clean checkout, the verified licensed CSV, a new run directory under the sibling `cc_fraud_detection_evidence` workspace, and Python 3.11.9 with scikit-learn 1.9.0, pandas 3.0.3, NumPy 2.4.6, SciPy 1.17.1, CatBoost 1.2.10 and threadpoolctl 3.6.0. Run the benchmark module's `freeze`, `score`, and `evaluate` stages in that order with `--data` and `--run`. Pin the SHA-256 reported at freeze and score with `--freeze-sha256` and `--scores-sha256`. For the sensitivity, run `scripts.ulb_overlap_sensitivity prepare` after freeze and before primary evaluation, then `evaluate` after the primary endpoint with the same freeze and score pins and `--mask-sha256` from the prepare receipt. The fresh run's timestamps and artifact receipts identify that execution. [Benchmark command](../../scripts/run_ulb_benchmark.py) · [Sensitivity command](../../scripts/ulb_overlap_sensitivity.py).
