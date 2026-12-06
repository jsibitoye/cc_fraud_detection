# Thresholds, source dependence and review capacity in card fraud detection

**Joshua Seyi Ibitoye**

Research manuscript | Review edition - December 5, 2026 (Central Time)

## Abstract

This study evaluates source dependence, imbalance handling and constrained investigation in card fraud detection. A hash-verified historical Random Forest detected none of 2,536 fraud-labeled transactions from one synthetic source; source-specific differences persisted across 50 archived configurations. On ULB-Worldline transactions, validation threshold selection reduced the calibrated F1 advantage of logistic regression with SMOTE from 0.08180 to 0.04682 on an exposed chronological cohort. In the independently developed Handbook simulation, no prespecified oversampling contrast gained F1 at a common calibrated 0.50 threshold. With 50 reviews per day over 43 simulated days (2,150 total), Random Forest with history identified 1,025 fraud labels versus 875 for amount-first ranking. These benchmarks support evaluation under defined information and capacity constraints, not conclusions about issuer effectiveness.

## 1. Research question

Payment fraud is an imbalanced classification problem in which the number of transactions a reviewer can investigate is limited. This work studies whether validation-based threshold selection changes the benefit of oversampling, whether decision-time features generalize across source populations, and how many fraud-labeled records different methods identify at the same review capacity. The contributions are a source-level audit of a preserved synthetic experiment, matched comparisons on two separately sourced public benchmarks, and a reproducible human-review workflow for a frozen research policy.

## 2. Related work

Dal Pozzolo and colleagues model verification latency, class imbalance and changes in transaction behavior in card-fraud evaluation [1]. Their work on undersampling explains how changing the training class prior can distort probability calibration while leaving some rankings unchanged [2]. Chawla and colleagues introduce synthetic minority oversampling [3]. Saito and Rehmsmeier show why precision-recall displays convey performance on rare outcomes that an ROC curve alone can obscure [4]. The Fraud Detection Handbook provides a controllable simulator and explicit rankings under a bounded number of investigations [5]. Together these motivate independent preprocessing, calibration and threshold selection, alongside tests of ranking quality at fixed review capacity.

## 3. Official payment statistics

The European Central Bank and Banco de Mexico supply context for operational fraud controls. In the first half of 2025, Euro area issuers reported 26.22 card-details-theft frauds per 100,000 remote card payments in the strong customer authentication stratum and 61.85 without strong customer authentication. The numerator and denominator were matched by period, geography, transaction role, channel and authentication status. These were observed populations with potentially different initial fraud exposure. In Mexico, 76.51% of online credit-card purchase requests were authorized during April-June 2026 and chargebacks totaled 0.34% of authorized payments. Chargebacks cover disputes beyond confirmed fraud. Both releases publish aggregates and omit investigator queue admissions. [Industry source verification](../../docs/research/public-payment-data.md) [6, 7].

## 4. Historical source dependence

The canonical synthetic dataset contains 499,985 rows and 62,500 fraud labels. Verified six-field source linkage traced rows to original v3 and original v4. Original v4 contributes 50,000 fraud labels and assigns the class before drawing several basic inputs and risk scores. The generating and labeling process for original v3 remains unresolved. Canonical time and amount derivations also contain synthetic assumptions. A separately preserved training-only preprocessor recreates fitted amount statistics in the exact artifact replay. [Historical data and feature provenance](../../docs/research/provenance-v1/data-card.md).

The original v5 Random Forest used a threshold of 0.80. Its 99,997-row test set produced 9,475 true positives, 8 false positives, 3,025 false negatives and F1 of 0.8620. The saved estimator reproduced decisions exactly, with a maximum score discrepancy of 2.22e-16. It detected zero of 2,536 fraud-labeled original-v3 rows. All 500 trees contained a merchant split whose cutoff separated the two encoded source ranges. In a paired intervention, changing only the encoded merchant value moved mean original-v3 legitimate and fraud scores from about 0.264 to about 0.74. Some substitutions combine features absent from the data, so the probe identifies the fitted model's dependence on the field. [Fitted-artifact diagnostic](../../reports/validation_2026_12_05/historical-rf-source-failure.md).

| Source | Test rows | Fraud labels | ROC-AUC range, 50 configurations | Zero detections after threshold selection |
| --- | --- | --- | --- | --- |
| Original v3 | 49,937 | 2,536 | 0.4881 to 0.5083 | 43 |
| Recovered original v4 | 50,060 | 9,964 | 0.9777 to 0.9967 | 0 |

![Within-source ROC-AUC by archived model family](historical-source-ranking.png)

Figure 1. Each marker represents a preserved configuration evaluated on one historical test population. The comparison includes five feature versions and two historical imbalance recipes per family.

In 25 matched model-family and feature-version pairs, the historical SMOTE recipe's mean F1 advantage at a common 0.50 threshold was 0.02406. Selecting thresholds by validation F1 over all distinct scores reduced the observed historical test advantage to 0.000048. Original v4 accounted for most of the historical benefit. Its mean paired difference fell from 0.03207 to 0.000090. The archived recipes also changed weighting and some preprocessing. The historical data and repeated use of its test split limit these estimates to retrospective diagnostics. [Source matrix](../../reports/validation_2026_12_05/historical-source-matrix.md) · [Threshold sensitivity](../../reports/validation_2026_12_05/historical-threshold-sensitivity.md).

## 5. Public benchmark evaluation design

The [ULB-Worldline release](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) supplies two days of real anonymized European card payments in 2013. All 284,807 rows were audited against the documented schema and expected 492 labeled frauds. The private archive preserves the data bytes, eligibility order, split manifest, model and calibration hashes, and final scores. Time is sample-relative and the anonymous PCA features provide no account or merchant identities. The original frozen ULB run is preserved. The extended ULB comparison evaluates new configurations on the exposed chronological benchmark; the two studies cannot be treated as independent tests of superiority. [ULB data and audit](../../reports/ulb_consolidated_2026_12_05/data-card.md).

The Handbook benchmark regenerates the authors' independent synthetic histories and provides stable simulated customer and terminal identifiers. A fixed label-delay assumption governs contribution to lagged fraud features. The chronological design separates fit, tuning, calibration, cutoff selection and test through embargoes. Models receive only features available before scoring. Retrospective ranking across a period, ranking after a daily batch closes, and threshold-based admission as transactions arrive answer distinct questions. The simulation labels support controlled experiments on feature validity and review workload. [Handbook benchmark methodology](../../docs/research/handbook-benchmark-protocol.md).

## 6. ULB results

The original frozen study compared CatBoost, logistic regression and amount-first ranking on 42,439 later-time rows with 52 fraud labels. At exactly 209 reviews, they identified 42, 40 and one fraud, respectively. Excluding 1,151 rows with exact predictor matches in mature development left 203 reviews per method and the same numbers of identified frauds. The source contains no identifiers with which to measure unobserved dependencies.

The extended run evaluated 31 declared configurations. Treatment comparisons used common training and evaluation rows, with resampling restricted to model fitting. All 31 configurations used the same later-time cohort. For the prespecified logistic regression contrast, numeric SMOTE gained 0.08180 F1 over unweighted fitting at calibrated threshold 0.50. The gain was 0.04682 after validation threshold selection. The difference between gains was 0.03498, and removing one observed hour at a time yielded 0.01902 to 0.05795. At raw score threshold 0.50 the SMOTE difference was -0.14846. Calibration and cutoff definitions therefore materially affect the conclusion. At 209 hourly batch reviews, logistic regression with SMOTE found 41 fraud labels and unweighted logistic regression found 40. Calibration and validation contained 33 and 25 frauds respectively. The six review-capable hours were too few for the prespecified paired interval method. [ULB treatment protocol](../../docs/research/ulb-treatment-protocol.md) · [Aggregate result](../../reports/ulb_consolidated_2026_12_05/summary.json).

![Precision-recall and calibration on the exposed ULB benchmark](ulb-ranking-calibration.png)

Figure 2. Ranking and calibration on the ULB chronological comparison. Figures describe the same exposed terminal cohort and record the fitted methods under the separate experimental protocol.

## 7. Handbook simulation results

The final 43 simulated days contain 412,221 payments and 3,673 fraud labels. With 50 daily batch reviews, each ranking consumed 2,150 slots. Random Forest, XGBoost and CatBoost with history features captured more fraud-labeled rows than amount-first ranking on this realization. Adding the history features to logistic regression reduced total captures from 863 to 825 at the same quota. The paired seven-day-block sensitivity interval for the difference of -38 was [-89, 24.05]. Persistent customers and synthetic episodes may span blocks, so this interval describes sensitivity to the assumed sampling units.

| Daily batch policy | Reviews | Fraud labels found | Recall |
| --- | --- | --- | --- |
| Random Forest with history | 2,150 | 1,025 | 27.91% |
| XGBoost with history | 2,150 | 1,005 | 27.36% |
| CatBoost with history | 2,150 | 979 | 26.65% |
| Amount first | 2,150 | 875 | 23.82% |
| Logistic regression with amount and time | 2,150 | 863 | 23.50% |
| Logistic regression with history | 2,150 | 825 | 22.46% |
| Uniform random allocation, analytical expectation | 2,150 | 19.16 | 0.52% |

Under the chronological streaming admission rule, Random Forest used 1,493 reviews and captured 969 fraud labels. That rule may leave slots unused and is evaluated separately from the fixed daily batch. Customer-level ranking uses simulated customer IDs and counts unique fraud-affected customers in each window. Amount totals represent fraud-labeled payments selected by the policy in simulation units.

The forest's gains were concentrated in the generated customer-compromise scenario. It found 791 customer-compromise frauds while amount-first found 640. Both policies found 226 amount-rule frauds. The forest found eight of 2,329 terminal-compromise frauds, compared with nine for amount-first. Final scenario codes may overwrite earlier generated assignments. This breakdown limits the interpretation of pooled gains.

![Temporal prevalence, ranking, review budget and calibration on the Handbook simulation](handbook-benchmark.png)

Figure 3. Performance and outcome rates on the independently generated synthetic cohort. Review capacity curves apply the same allocation to competing methods within each daily window.

Random oversampling on logistic regression with history had a tuned F1 difference of -0.06465 against its unweighted control in the primary seed. The two additional matched seeds yielded -0.04691 and -0.08131. Numeric SMOTE on the amount and time configuration had a tuned difference of -0.03887 after a zero difference at calibrated threshold 0.50. The simulation supplied no positive fixed-threshold oversampling advantage in these prespecified contrasts. [Handbook aggregate results](../../reports/handbook_2026_12_05/benchmark-result.json).

## 8. Interpretation and reproducibility

Threshold selection attenuated the measured calibrated oversampling advantage in the prespecified ULB contrast. Validation tuning also made the unweighted recipe more favorable in the selected Handbook contrasts. Across the sources, the findings depend on calibration, the treatment, the feature set and the affected cohort. The results do not establish a consistent operational benefit from oversampling. Equal-capacity batch results document the number of fraud-labeled records identified in the tested periods. The ULB gain of one or two labels is descriptive. Gains on the Handbook benchmark reflect performance under its generator.

Research records include data checksums and source receipts, frozen configurations, disjoint roles for model fitting and decisions, stored prediction files, artifact commitments and commands to reproduce aggregate results without fitting. Permitted reviewers can run the benchmark from the original ULB release or regenerated Handbook records. The research application verifies the preserved ULB artifact, ranks the authorized cohort and records human dispositions with an aggregate evidence export. The original historical models retain their distinct feature definitions and replay scope. [Reproduction guide](../../docs/research/reproduction.md) · [Model cards](../../docs/research/model-cards.md) · [Data-use assessment](../../docs/research/consolidated-data-usage.md).

Future work requires independently observed payment features, an eligible population with documented review decisions, and mature outcomes across transactions an issuer did and did not review. A valid operational assessment would compare both policies at identical investigator capacity and explicitly address partially observed outcomes and interventions. The measured results support independent evaluation of research methods and the local software workflow.

## References

[1] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi and G. Bontempi. Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. IEEE Transactions on Neural Networks and Learning Systems 29, 2018, 3784-3797. [DOI](https://doi.org/10.1109/TNNLS.2017.2736643).

[2] A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium Series on Computational Intelligence, 2015, 159-166. [DOI](https://doi.org/10.1109/SSCI.2015.33).

[3] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer. SMOTE: Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research 16, 2002, 321-357. [DOI](https://doi.org/10.1613/jair.953).

[4] T. Saito and M. Rehmsmeier. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE 10, 2015, e0118432. [DOI](https://doi.org/10.1371/journal.pone.0118432).

[5] Y.-A. Le Borgne, W. Siblini, B. Lebichot and G. Bontempi. Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook. 2022. [Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/).

[6] European Central Bank. Card payments and cash withdrawals using cards, including fraud data (PCP). Source snapshot retrieved December 5, 2026. [ECB statistics](https://data.ecb.europa.eu/data/datasets/pcp/data-information).

[7] Banco de Mexico. Operations in POS from Electronic Commerce (CF621), series SF273483 and SF273489. Source snapshot retrieved December 5, 2026. [Economic Information System](https://www.banxico.org.mx/SieInternet/consultarDirectorioInternetAction.do?accion=consultarCuadro&idCuadro=CF621&locale=en&sector=21).
