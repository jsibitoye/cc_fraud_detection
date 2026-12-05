# Historical synthetic transaction data card

December 5, 2026 · Version 1

## Scope

The preserved June 2026 research baseline at `c8de58f03753418936eaef76bb43bf24f27dd02c` contains 499,985 synthetic transaction rows. It includes 62,500 fraud-labeled rows and 437,485 legitimate-labeled rows, a fraud prevalence of 12.500375%. This is an internal synthetic reproduction population for evaluating historical experiments and investigating methodological choices. Its observations supply no evidence from real payment authorizations, investigations or confirmed customer losses.

`data/research_master_dataset.csv` and `data/dataset_v5.csv` have identical SHA-256 digests, `f8d9d2936420f416c33e95bf5897f801c48126790600d1e5d7dce97825483ead`. The five feature versions are exact ordered projections of that master, with 8, 11, 13, 21 and 23 stored columns, respectively. Their column counts include the target and key. The [feature provenance register](feature-provenance-register.md) covers every stored field.

## Source and label-generation evidence

The merged input contains 849,999 rows in three verified contiguous slices. “Original v3,” “original v4” and “original v5” refer to `nigeria_credit_card_fraud_dataset_v3.csv`, `nigeria_credit_card_fraud_dataset_v4.csv` and `nigeria_credit_card_fraud_dataset_v5.csv`. They have different populations from the similarly named canonical feature versions.

| Original input | Rows in file | Fraud-labeled | Rows included in merge | Origin |
| --- | ---: | ---: | ---: | --- |
| v5 | 350,000 | 35,000 | 350,000 | All 193,547 distinct rows already occur in original v4. |
| v4 | 250,000 | 50,000 | 250,000 | Recovered NumPy/pandas generator, with 14 additional exact row copies inside this file. |
| v3 | 250,000 | 12,500 | 249,999 | Earlier synthetic source with unresolved generation procedure. The merge omits its final legitimate-labeled row. |

The recovered `datagen.py` has Git blob ID `b9038cc63d49dfb55411e6c111a54509957de4ba`. Its content is accessible with `git show bdfecbf:datagen.py`, and it was removed from the active tree in `8bfdd41`. An in-memory replay with the final CSV write omitted reproduced all 250,000 rows and all columns of original v4 in order. Git locates the generator source. The replay establishes correspondence to the preserved data without establishing a historical execution date.

The original v4 generator assigns `FraudFlag` from the generation branch. It draws amounts, merchant names, categories and card types using different distributions for fraud and legitimate rows. It also applies different `MerchantRisk` and `CardRisk` functions in the two branches. For example, the archived card-risk value exactly equals the assigned label for all 84,914 original v4 rows whose card type is `Mastercard`. The archived merchant-risk value exactly equals the assigned label for all 45,586 original v4 `ElectroMart` rows.

The final canonical data contains 249,986 distinct transactions from this recovered generator, including 50,000 of the canonical population’s 62,500 fraud labels. Original v3 supplies the other 249,999 rows, including 12,500 fraud labels. Its amount and both risk scores have univariate ROC-AUC values close to 0.50 against the stored labels. The corresponding original v4 amount, merchant-risk and card-risk ROC-AUC values are 0.9754, 0.7083 and 0.8005. These calculations describe the archived input distributions. The original v3 label rule and source rights remain unestablished.

## Rebuild and input quality

The canonical rebuild drops 350,014 extra exact copies from the stack and removes zero additional rows by generated transaction ID. A read-only invocation of the original rebuild function reproduced the canonical values in memory, with a 1e-12 absolute tolerance on floating-point fields. The merge has SHA-256 `195c48a2904ca487847f387d89ff7844ed0da5675114f620443b77e8f84a1c69`. It contains zero missing or invalid binary fraud labels, zero missing or nonfinite amounts, zero amounts below 0.01, and zero nonfinite or missing risk entries.

The observed inputs bypassed the canonical generator’s missing-amount imputation, invalid-label fallback and missing-risk median imputation. Both risk indicators have an observed input range of 0–3, so the complete-input scaling to 0–1 changed 323,088 merchant-risk values and 242,681 card-risk values across the 499,985 exact-deduplicated rows. The archived CSVs contain amount and distribution features calculated before splitting. The model pipeline recomputes the distribution-dependent amount features on the applicable training folds. Its resulting features still inherit the confirmed class conditioning in original v4 source features.

The merged input has 600,000 time-only rows, comprising the original v4 and v5 slices. The canonical build uses `2024-01-01` for their date component. The final master has 251,426 rows dated January 1, 2024, including 249,986 from original v4 and 1,440 from original v3. The preserved inputs required zero fallback-to-noon fills for missing or invalid time. Remaining date-like values come from original v3, whose generation and operational time semantics remain unknown. These timestamps support a synthetic time-of-day comparison, with label-delay and temporal evaluation reserved for data with established chronological provenance.

## Archived preparation paths

| Path | Verified role and consequence |
| --- | --- |
| [`data/clean_merged_master.py`](../../../data/clean_merged_master.py) | Writes the older clean master after parsing, filling and deduplication. It includes full-input category and global medians, category-mode fill, a default legitimate label, and target-derived merchant/card fraud-rate fallbacks. No missing risk inputs were found in the audited merge. |
| [`data/enhance_master_dataset.py`](../../../data/enhance_master_dataset.py) | Writes the older enhanced master, remaps some categories, and chooses weighted subcategories. Gaming subcategory weights explicitly use the target. It also contains full-input amount and label-derived risk fallbacks. The canonical rebuild bypasses this enhanced master. |
| [`data/create_stratified_versions.py`](../../../data/create_stratified_versions.py) | Writes an earlier increasing-size stratified-sample series from the enhanced branch. The preserved archived sizes are 100,000 through 499,985. These files are distinct from the canonical same-population feature projections. |
| [`data/genrate_all_versions.py`](../../../data/genrate_all_versions.py) | Legacy size- and prevalence-controlled sampling. It can sample with replacement and jitter continuous features, and it can fill or derive risk from target means and default invalid labels to legitimate. |
| [`scripts/generate_v5.py`](../../../scripts/generate_v5.py) | Legacy size-controlled resampling. Its fraud upsampling path jitters every numeric column, which can alter labels and flags. The preserved original v5 contains exactly binary labels and repeats original v4 rows, consistent with a replacement-sampling lineage. Tool equivalence alone does not establish the exact command that generated v5. |
| [`scripts/generate_all_versions.py`](../../../scripts/generate_all_versions.py) | Builds the canonical master directly from the stacked source. It removes exact copies, normalizes source fields, creates a target-dependent hash for historical identity, and assigns canonical subcategories using a category-specific hash rule. |
| [`scripts/validate_datasets.py`](../../../scripts/validate_datasets.py) | Provides structural checks and reconstructs a 20% row-level check split. Unique identifiers and this check alone cannot establish statistical independence or absence of target leakage. |

The older 250,000- and 350,000-row experiment outputs, archived copies and the earlier stratified series are retained as distinct historical lineages. Their performance is excluded from the same-population comparison. The initial Git tree also contains original v1 and v2, each with 200,000 rows. Those files were not included in the canonical merge.

## Split integrity and dependence

The historical split was reproduced using randomized stratification with seed 42, first setting aside 20% for test and then allocating 25% of the remainder to validation. Twenty saved Random Forest validation/test files agree in ordered transaction IDs, labels and split markers across the five feature versions and two imbalance treatments. The train partition is reconstructed as the remaining assigned rows.

| Partition | Rows | Fraud-labeled | Original v3 origin | Original v4 origin |
| --- | ---: | ---: | ---: | ---: |
| Train | 299,991 | 37,500 | 150,064 | 149,927 |
| Validation | 99,997 | 12,500 | 49,998 | 49,999 |
| Test | 99,997 | 12,500 | 49,937 | 50,060 |

- The label-free exact signature uses amount, merchant, category, card type, location and canonical time. It identified zero repeated groups and zero contradictory-label groups in the canonical master. The exact check also found zero label conflicts among exact-deduplicated raw rows using raw time representation.
- A proximity sensitivity check connects adjacent amounts when all other signature fields match and the amounts differ by at most the greater of one naira and 0.1% of the lower amount. It found 758 candidate groups containing 1,521 records. Of these, 401 groups containing 806 records cross split boundaries, and 24 candidate groups contain both labels. Similar amounts support a dependency inquiry but do not establish shared transactions or erroneous labels.
- All 14 merchant labels occur in all three partitions, as do both upstream source origins. Merchant names can be categories or synthetic labels. The dataset provides no stable cardholder, account, real merchant group, or original synthetic sequence identifier that could certify group disjointness.
- Generated transaction IDs are unique in the master and incorporate the label. They support historical replay of individual rows. They cannot establish statistical independence, identify contradictory labels or group related synthetic observations.

The historical test outcomes contributed to ranking model configurations. They can be used for descriptive reproduction and refinement of research questions. A new final evaluation needs frozen selection criteria, explicit point-in-time feature rules, an independent or justified group-separated dataset, and a split manifest verified before training.

## Historical performance by origin

The saved canonical v5 Random Forest predictions for the no-SMOTE run, evaluated at the recorded threshold of 0.80, yield true-positive decisions exclusively for records from the recovered original v4 generator. Recall was 95.09% on that source and 0% on original v3. The source-specific ROC-AUC values use the saved scores before thresholding.

| Original source | True negative | False positive | False negative | True positive | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| v3 | 47,401 | 0 | 2,536 | 0 | 0.497373 |
| v4 | 40,088 | 8 | 489 | 9,475 | 0.996731 |
| Pooled | 87,489 | 8 | 3,025 | 9,475 | 0.931370 |

This retrospective attribution uses the same trained estimator and operating point in both subsets. The origins differ simultaneously in feature generation, target assignment and prevalence, so the contrast cannot isolate the incremental benefit of any single feature or establish model transfer to another population.

## Use, rights and reproducibility

The documented uses are local historical reproduction and controlled methodological study. No complete permission chain, redistribution license or commercial-use permission was established for the entire merged source and its derivatives. Controlled reviewers need independently authorized data access. Label-generation evidence and synthetic evaluation counts support claims about the recorded experiment; real-world fraud effectiveness, account takeover and operating economics require separate evidence.

The [aggregate audit command](../../../scripts/audit_dataset_provenance.py) reads the preserved inputs, replays the historical rebuild in memory, reconstructs the historical assignments, and writes aggregate JSON to standard output. From the repository root, run:

```text
python -B scripts/audit_dataset_provenance.py
```

The audit ran with Python 3.11.9, NumPy 2.4.6, pandas 3.0.3 and scikit-learn 1.9.0. For source-replay verification, inspect the recovered generator before executing its in-memory generation section, which ends immediately before the historical CSV writer. Historical writer entry points modify dataset files.
