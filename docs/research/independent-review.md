# Independent evaluation guide

This is an invitation to critically assess the credit card fraud research and software, not a request for endorsement. The public dashboard presents recorded aggregate benchmark results and a separate hypothetical calculator; it does not run a trained model. The review workbench performs local inference on the exact authorized ULB release. No independent review outcome is asserted.

## 1. Start with public materials

- [Research dashboard](https://fraud-intelligence-lab.onrender.com/)
- [Review-edition manuscript PDF](../../publication_package/revision_consolidated_2026_12_05/card-fraud-research-review-edition.pdf) and [editable manuscript source](../../publication_package/revision_consolidated_2026_12_05/manuscript-review.md)
- [Manuscript revision history](../../publication_package/README_publication_package.md)
- [Evidence manifest](../../dashboard/evidence-manifest.json) for the original frozen research sources
- [Review-edition verification record](../../publication_package/revision_consolidated_2026_12_05/review-edition-verification.md)
- [Research reproduction guide](reproduction.md)
- [Data-use assessment](consolidated-data-usage.md)
- [Model cards](model-cards.md)

Record the checkout's full Git SHA, the dashboard footer's release SHA, evaluation date, your relevant qualifications, and any relationship to the author. The research artifacts are pinned separately from the presentation release. The researcher reports starting this project in 2021; this is an author-reported project-history statement, not independently dated evidence. The June 2026 preserved baseline and December 2026 research and release records retain their own dates. Do not infer that the December experiments or dashboard existed in 2021.

## 2. Choose the evaluation scope

| Scope | What is available | Access required |
| --- | --- | --- |
| Public scientific review | Manuscript, protocols, source code, aggregate benchmark results, limitations | Public |
| Independent method reproduction | ULB original release, independently regenerated Handbook data, documented scripts | Compliant source acquisition and matching runtime |
| Exact frozen ULB workbench | Local scoring, ranked queue, masked evidence, reviewer decisions and aggregate export | Original authorized four-file model set and exact CSV |
| Historical fitted-artifact replay | Archived predictions and historical data/model provenance | Separate authorization for restricted original artifacts |
| Actual issuer-control validation | Not conducted in this study | Future authorized matched issuer data and mature outcomes |

A new model fitted with the public protocol is not the original frozen artifact. Do not bypass the workbench hash pins or substitute a different CSV. If a required item is unavailable, label the corresponding check blocked or not assessed.

## 3. Workbench access preflight

The workbench instructions are in [reviewer_app/README.md](../../reviewer_app/README.md). They specify Windows AMD64 CPython 3.11.9, Node.js 24.14.0, npm and a local Docker engine running Linux containers. A fresh private workspace is required for each reviewer. Obtain the following through an approved channel; these materials are not distributed by the static site.

| File or input | Expected identifier |
| --- | --- |
| Frozen artifact directory | run-cd9905c |
| freeze.json | SHA-256: 08e73250b6e05a50ce0d91e8950f1fc0a66795be88134e09be6a618f04c75e61 |
| catboost.cbm | SHA-256: 24f8fd9da3ed556ef95de73bb687dcc8fdfb6eb42997d6960137aef1de770ff8 |
| linear-and-calibration.json | Original file referenced by the pinned freeze manifest |
| validation.json | Original file referenced by the pinned freeze manifest |
| creditcard.csv | SHA-256: 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89 |
| Optional historical diagnostic | Authorized historical-v5-rf-source-diagnostic-v2.json |

The artifact owner must verify the transfer rights and provide the exact original files or arrange a controlled local evaluation. Download the original ULB dataset under its published terms. Hash verification establishes file identity, not legal permission. Do not send private keys, operator credentials, real customer records, payment credentials or unapproved artifacts.

Before running the documented startup command, record the clean checkout SHA and verify the hashes with PowerShell's Get-FileHash. Use the existing startup and scoring integrity checks. Run the documented unit and end-to-end tests in a separate evaluator workspace. The test suite may append review events; do not reuse a real reviewer session for automated tests. Capture actual results and identify anything not executed.

## 4. Scientific and functional checks

These are questions for the reviewer to investigate, not conclusions to adopt.

- Confirm source lineage, feature availability at decision time, class counts, chronology, split separation, fit-only preprocessing, validation-only decisions, calibration and leakage safeguards.
- Recalculate historical confusion counts and test the reported source-dependence diagnosis where original inputs are authorized. Investigate alternative explanations and source-specific generalization.
- Recompute the ULB fixed-budget comparisons and exact-predictor-overlap sensitivity. Check that all methods use identical eligible rows and capacity. The small numbers of fraud labels and time windows warrant descriptive interpretation.
- Recompute the Handbook batch comparisons using 50 daily reviews over 43 simulated days (2,150 total), and examine the individual fraud scenarios, including terminal-compromise limitations. Distinguish synthetic batch and streaming policies.
- Evaluate the oversampling comparisons, including calibration and threshold selection, treatment-specific conclusions, exposed cohorts and uncertainty limitations.
- Where authorized, run the local workbench, verify the model and input hashes, import the benchmark, compare deterministic scoring and queue ranking, record a blinded disposition, inspect the audit trail, test authorization and revocation, and verify aggregate export integrity.
- Assess the dashboard in a production browser, including mobile Safari or clearly labeled WebKit emulation, keyboard navigation, chart readability, accessibility and supported budget controls. Public replay must not be mistaken for live inference.
- Assess novelty against relevant literature, scientific reproducibility, practical significance and the boundaries of potential financial cybersecurity applications.

## 5. Independent report

Use your own judgment and preferred report format. State the exact evidence reviewed, procedures executed, observed outputs, reproducible discrepancies, limitations, conflicts of interest and conclusions. Separate independently reproduced measurements, checks of archived aggregates, developer-reported results and untested claims. Include negative or inconclusive findings. Provide any remediation suggestions independently. Do not sign an assessment of work you did not perform.

Do not infer production banking effectiveness, actual losses prevented, peer review, commercial deployment or issuer adoption from this research release. No predetermined favorable conclusion is required.
