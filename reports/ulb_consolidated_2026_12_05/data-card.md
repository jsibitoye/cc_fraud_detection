# ULB / Worldline public credit-card transaction data

December 5, 2026 · TensorFlow mirror of ULB/Worldline release 3

## Source and rights

The Machine Learning Group at Université libre de Bruxelles and Worldline collected these European card transactions in September 2013. The public data contain anonymized PCA components and a released binary fraud outcome. The [original release](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) identifies both the research collaboration and its associated publications. The [IEEE transaction-modeling paper](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf#page=8) describes the connection between the larger 2013 research cohort and its anonymized public extract. The [TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) independently documents the official mirror used for this audit.

The 150,828,752-byte [TensorFlow CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) downloaded at 22:48 UTC on December 5, 2026, matched the previous original Kaggle extraction byte for byte with SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. The [original machine-readable release listing](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) identifies ODbL 1.0 for the database and DbCL 1.0 for the contents. The documented terms support research use. DbCL permits commercial use within licensed content rights, and ODbL conditions apply to relevant public database and derivative or produced-work uses. The project preserves attribution and direct acquisition instructions. Raw data, row-level predictions and fitted artifacts stay in approved local research storage. Any model distribution or product use should be assessed against the release terms, rights in the artifact and privacy constraints for that use. The release supplies no direct card or account identifier. The project does not link rows to individuals. [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

## Verified integrity and exploratory characteristics

| Measurement | Finding |
| --- | ---: |
| Rows | 284,807 |
| Columns | 31 |
| Fraud labels | 492 |
| Legitimate labels | 284,315 |
| Fraud prevalence | 0.1727486% |
| Missing cells, nonfinite values or nonbinary outcomes | 0 |
| Elapsed time range | 0 to 172,792 seconds |
| Distinct elapsed seconds | 124,592 |
| Largest same-second tie | 36 rows |
| Exact complete-row duplicate groups | 773 groups comprising 1,854 rows |
| Extra exact duplicate copies | 1,081 |
| Label contradictions within exact predictors including time | 0 groups |
| Exact model-input repeat groups excluding time | 5,149 groups comprising 14,293 rows |
| Quantized repeat groups at a 0.001 grid across all model predictors | 5,154 groups comprising 14,303 rows |
| Evaluation rows with an identical predictor vector in mature development | 1,151 |

The stable column schema is `Time`, `V1` through `V28`, `Amount` and `Class`. The 29 numeric model predictors are all finite. Rounded-grid matches are a diagnostic for similar vectors. They do not identify common cards or repeated authorizations. The preserved benchmark excludes all members of exact `Time` plus predictor repeats without looking at labels, keeps tied elapsed times within the same role, and reports an exact model-feature overlap sensitivity. The release does not identify card, customer, merchant, terminal, or review assignment. Source membership is constant within this release.

Reported amount has median 22.00 for legitimate labels and 9.25 for fraud labels in the release's amount units. There are 1,798 legitimate-labeled and 27 fraud-labeled zero amounts. `V17` and `V14` have the largest absolute marginal Pearson correlations with the binary label, at −0.3265 and −0.3025. PCA components do not reveal the business meaning or precise date of original inputs. Their upstream fit population is undisclosed. The source is ordered by elapsed time, spans approximately 48 hours and reports no separate date of fraud confirmation. The research role clock is relative. The report does not infer periods before release start, operational outcomes or national representativeness. The [aggregate audit](audit.json) contains the full column-specific schema, distributions, contrast counts, correlations and split hashes.

![Hourly fraud prevalence and class-specific amount distribution](ulb-exploratory.png)

## Appropriate research uses

The release supplies real card transaction inputs and outcomes suitable for a retrospective tabular methodology benchmark. Its short follow-up, undefined entities and undisclosed upstream PCA preclude independent card-level analysis, real-time availability assertions and conclusions about current fraud controls. The Handbook benchmark supplies complementary synthetic, chronological histories with public generator semantics. ULB ranks higher for evidence from observed transactions. The Handbook ranks higher for testing customer history and label-delay procedures. Neither source supplies actual bank investigator decisions.

## Reproduction

Download the public mirror and verify the SHA-256 above. With the repository research environment initialized, run `python -B -m scripts.audit_ulb_public_release --data <verified-creditcard.csv> --output <new-output-directory>` from the repository root. The 79,440-byte aggregate audit JSON SHA-256 is `0f9ff947f0f65a726413927baa259ced80cde16676108ab52a50a65797c2fe6d`. The [treatment study protocol](../../docs/research/ulb-treatment-protocol.md) fixes the comparison and its claim boundaries.
