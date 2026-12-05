# Fraud Detection Handbook simulation data card

The modeled population is a synthetic stream of card transactions. The simulation was developed by Yann-Aël Le Borgne, Wissam Siblini, Bertrand Lebichot and Gianluca Bontempi for the 2022 *Reproducible Machine Learning for Credit Card Fraud Detection* handbook. Its calendar dates are simulated. The customer identifier is a convenient proxy for grouping investigation queues and does not identify a cardholder. [Handbook and attribution](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook#license) · [Simulation specification](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).

## Verified regeneration

The benchmark uses a private regeneration from upstream revision `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`, with 5,000 customer profiles, 10,000 terminal profiles, 183 simulation days, seed defaults from the standard settings and radius 5. It uses the pinned notebook definitions and iterates the customer profiles in order to retain identifiers under pandas 3. The source notebook digest is `3906c03740e37ecf1606f548fa937a2e8664127f76a54edad43d1bd64e9a731b`. The output `handbook.csv.gz` is 33,494,931 bytes with SHA-256 `e66b7e36b75081cbc2233b509859da10b5b467e83982f7eab85ab598d447b509`. The regenerated event count matches the upstream documented total. [Regeneration command](../../scripts/regenerate_handbook_dataset.py) · [Pinned upstream notebook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook/blob/81cf7d1714bb7b2f5b496407d9055d91dc68dc25/Chapter_3_GettingStarted/SimulatedDataset.ipynb).

| Statistic | Observed value |
| --- | ---: |
| Simulated transactions | 1,754,155 |
| Fraud-labeled transactions | 14,681 |
| Legitimate-labeled transactions | 1,739,474 |
| Overall fraud prevalence | 0.83693% |
| Active customer identifiers | 4,990 |
| Active terminal identifiers | 10,000 |
| Distinct elapsed days | 183 |
| Predictor and identification columns | 7 |
| Outcome and scenario columns | 2 |
| Repeated observable fingerprints | 0 |
| Additional adjacent near-neighbor pairs | 0 |

All generated columns passed the expected schema and value checks. The source has nine columns, finite observed numeric values, stable sequential transaction identifiers and no missing cells. The actual event interval begins April 1, 2018, at 00:00:31 and ends September 30, 2018, at 23:59:57 on the simulation clock. The synthetic source has 4,990 active customers out of 5,000 configured profiles. Of the 4,971 customers observed during the final period, 4,961 had been seen in the full available fit period. The audit reports feature and amount distributions by class, correlations, daily counts and the distinct role denominators. [Machine-readable audit](../../reports/handbook_2026_12_05/source-audit.json).

The event generator selects customer locations and spending parameters, draws transaction times and amounts, and samples nearby terminals. The outcome generator then labels transactions above a fixed amount, temporarily compromises selected terminals, and alters some amounts for selected customers. Later scenario assignments can overwrite earlier codes. Accordingly, printed incremental fraud counts by rule can differ from the distribution of final scenario codes. The terminal and customer schedules, thresholds used to create labels, original identifier values and scenario codes stay out of all learners. The past-day feature aggregates use observed events, including legitimate and fraudulent transactions, with no outcome metadata. [Simulation mechanisms](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html#fraud-scenarios-generation) · [Benchmark protocol](handbook-benchmark-protocol.md).

## Use and distribution

The handbook publishes its notebook code under GPL v3 and its prose and images under CC BY-SA 4.0. The public raw-data repository presents the generated transactions as executable-format pickle files, and an explicit standalone data license was not identified for that repository. Reproduction uses the licensed simulation in isolation and exports local CSV data without deserializing the raw repository’s pickle files. The compatibility adapter retrieves the pinned notebook when run, and the reviewer application carries neither the notebook nor its GPL implementation. [Upstream code and prose licenses](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook#license) · [Raw-data repository](https://github.com/Fraud-Detection-Handbook/simulated-data-raw).

Academic evaluation and commercial-use decisions must consider the relevant material and license separately. GPL v3 permits running the licensed code and sets conditions when covered software is conveyed. Public release of the upstream raw archive, the locally generated rows, per-row predictions or model binaries is outside this benchmark’s distribution scope. Review materials use the original public links, regenerated-file digests, independently written evaluation code and aggregate statistics. The generated records concern synthetic entities and are not customer information. [GPL v3 terms](https://www.gnu.org/licenses/gpl-3.0.html).
