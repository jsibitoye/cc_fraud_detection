# ULB threshold, oversampling and review-capacity results

December 5, 2026 · [Registered comparison protocol](../../docs/research/ulb-treatment-protocol.md) · [Data card](data-card.md) · [Model cards](model-card.md)

## Main finding

Validation-based threshold selection reduced the primary Logistic Regression SMOTE F1 advantage from **+0.08180** at a common calibrated threshold of 0.50 to **+0.04682** at separate validation-selected operating thresholds. The attenuation was **0.03498 F1** on the 42,439-row public chronological evaluation with 52 fraud labels. With a common raw score cutoff of 0.50, SMOTE's F1 was lower by 0.14846, showing the importance of calibration when interpreting a common numerical threshold. These are paired descriptive comparisons on a previously exposed public cohort. The calibration and validation roles contained 33 and 25 fraud labels, respectively, below the 50-label support minimum. [Full aggregate outputs](summary.json).

| Logistic Regression at seed 1702 | Threshold policy | Fraud found | False alerts | Fraud missed | Reviews | Fraud F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unweighted | Calibrated 0.50 | 26 | 12 | 26 | 38 | 0.57778 |
| SMOTE | Calibrated 0.50 | 31 | 11 | 21 | 42 | 0.65957 |
| Unweighted | Validation F1 | 33 | 17 | 19 | 50 | 0.64706 |
| SMOTE | Validation F1 | 34 | 12 | 18 | 46 | 0.69388 |

## Model and feature comparisons

The same five model families were tested under no resampling, balanced class weights, random oversampling, random undersampling and numeric SMOTE. The following table shows the full-feature SMOTE contrasts to their own unweighted controls. The remaining matched contrasts and all exact thresholds, false-positive policies, confusion counts, calibration statistics and cost scenarios are in the aggregate JSON.

| Model family | SMOTE F1 gain at calibrated 0.50 | SMOTE F1 gain at validation-selected threshold | Attenuation |
| --- | ---: | ---: | ---: |
| Logistic Regression | +0.08180 | +0.04682 | +0.03498 |
| Decision Tree | +0.05431 | +0.09287 | −0.03856 |
| Random Forest | +0.00849 | +0.02828 | −0.01979 |
| XGBoost | +0.05485 | +0.04396 | +0.01089 |
| CatBoost | +0.01739 | −0.06290 | +0.08029 |

The two additional Logistic Regression SMOTE seeds yielded attenuation of +0.04844 and +0.02178. The direction held for this family on these seeds, while threshold selection increased the SMOTE advantage for Decision Tree and Random Forest. The stacked observations share the same terminal population and seed repeats do not yield independent samples. The observed sign and size vary with model family and calibration. No estimator is promoted from these results.

The amount-only ablation gave Logistic Regression average precision of 0.00169 using raw amount and 0.00404 using amount and fit-derived transformations. CatBoost gave 0.00310 and 0.00290, respectively. The unweighted full-feature versions achieved 0.63774 for Logistic Regression and 0.69784 for CatBoost. The comparison shows the role of released PCA predictors in this benchmark. It cannot identify the original operational attributes driving that signal. [Feature provenance](data-card.md#appropriate-research-uses).

## Equal review capacity

Each column allocates the same slots to every scoring policy. The retrospective columns rank the complete terminal period. The hourly column schedules a batch at the end of each elapsed hour and applies the frozen quota of 5 per 1,000 within that hour without carry. These are research queues. The target is the number of fraud labels within the review allocation.

| Research queue | Retrospective 25 | Retrospective 50 | Retrospective 100 | Retrospective 200 | Hourly 209 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amount first | 0 | 0 | 0 | 1 | 1 |
| Uniform random, expected | 0.031 | 0.061 | 0.123 | 0.245 | 0.256 |
| Logistic Regression unweighted | 22 | 33 | 39 | 40 | 40 |
| Logistic Regression SMOTE | 24 | 35 | 40 | 41 | 41 |
| Random Forest SMOTE | 25 | 38 | 41 | 42 | 42 |
| CatBoost unweighted | 24 | 38 | 39 | 39 | 40 |

At 209 hourly reviews, Logistic Regression SMOTE generated 168 false alerts and missed 11 labeled frauds. Its unweighted comparator generated 169 false alerts and missed 12. The hourly Random Forest SMOTE queue included 3,818.99 in reported units of fraud-labeled payments. The study has no prevented-loss endpoint. Its three configurable cost scenarios are hypothetical functions of reviews, false alerts and fraud misses. The random expectations and variances model uniform selection conditional on the fixed populations, not uncertainty in actual fraud incidence.

## Reliability and resource measurements

Leave-one-hour-out replays put primary contrast attenuation between +0.01902 and +0.05795. This is a sensitivity range. Interval estimation was withheld because only six review-capable hours were available and repeat-card dependence cannot be measured. A label-blind exact-input overlap sensitivity on 41,288 terminal rows retained all 52 positives and did not change the primary threshold contrast. Model-specific FPR ceilings are validation selection rules. For example, Random Forest SMOTE had realized FPR of 0.1156% on the terminal cohort at its validation 0.1% cutoff. The [aggregate summary](summary.json) preserves those test-side incidences and precision/recall.

The 31 fits and calibrations ran in 135.69 seconds, with a 1,018,781,696-byte observed peak Job Object commit and 13,316,118 bytes before evaluation. The job enforced one process, one CPU affinity bit and an 8 GiB memory ceiling. On previously transformed values, the unweighted Logistic Regression model-only p95 for 256 rows was 0.210 ms and observed throughput was about 1.67 million rows per second over 24 in-process repetitions. The unweighted CatBoost p95 for 256 rows was 0.695 ms and observed throughput was about 397,757 rows per second. These model-only timings omit validation, storage, transformations and application overhead.

![Precision–recall and reliability plots on the reused ULB terminal cohort](ulb-ranking-calibration.png)

## Reproduce and verify

Use the repository code associated with the [frozen protocol](../../docs/research/ulb-treatment-protocol.md), pinned Windows CPython 3.11.9 environment and original public bytes. Supply a fresh benchmark directory beneath the private evidence root. Install the [research dependency lock](../../requirements-research-win-amd64.txt) in a clean virtual environment. The release file hash is recorded in [the data card](data-card.md). Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `1` for local analysis. The fit launcher verifies process, affinity and memory restrictions. It inherits none of the previous ULB model state.

```powershell
$csv = '<verified ULB CSV>'
$run = '<new private run directory>'
python -B -m scripts.run_ulb_treatments freeze --data $csv --output $run
python -B -m scripts.run_ulb_treatments evaluate --data $csv --output $run --freeze-sha256 '<hash printed by freeze>'
python -B -m scripts.summarize_ulb_treatment_study --results "$run/evaluation/results.json" --results-sha256 '<hash printed by evaluate>' --output '<new aggregate-output directory>'
```

If fitting stops cleanly before freeze and checkpoint resource usage is recorded, run `freeze` with `--resume` against the same input, identical code and environment, and prior output folder. Verified completed arms are reused and elapsed compute is charged against the original budget. Interrupted outputs remain separate. For the recorded run, the policy pin is `d483c8db19a6345c4f5f3b91cf418e50d2fc0f7d6b01413d3dea388a915bb0df` and the private evaluation JSON pin is `28c98a7baa5eda69c1825c56b31898b1056aa795eed355d5ddde78f329abf71f`. Exact frozen source bytes therefore matter, including line endings. A source-only reproduction archive binds them, with SHA-256 `ccf9cac02ecb55167bf48264f4d0fdfaa993823fcae0bfcb05b6a1f0233f2da2`.

In a fresh Windows virtual environment, a hash-checked offline installation passed `pip check`. A separate process used the [artifact replay CLI](../../scripts/verify_ulb_treatment_artifacts.py) to verify all 31 project-created model files. It reproduced raw scores, calibrated probabilities and threshold decisions exactly on a fixed sample of 256 terminal rows per model, without fitting. The fresh verification receipt has SHA-256 `66a6d2aba700f77949809e1b7959db0ab2823d9255a32d1b3bdc0a291613f017`. The tracked aggregate summary has reproducible curves, table inputs and protocol fingerprints without row-level records. Raw CSV, frozen per-row scores, eventual outcomes, the 31 actual prediction files and fitted artifacts remain in the private evidence run.

The public JSON suppresses mean scores and label rates in calibration bins that contain one observation. Bin counts, performance metrics and queue comparisons retain their original values.
