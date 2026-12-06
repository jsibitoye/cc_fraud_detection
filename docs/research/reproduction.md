# Fraud research reproduction

Start with the [independent evaluation guide](independent-review.md) to select the appropriate assessment scope and access requirements.

## Results and materials

| Result | Inputs | Reproduction |
| --- | --- | --- |
| Historical threshold and model-family results | Authorized preserved June baseline inputs and 100 saved prediction files | [Historical replay](../../reports/validation_2026_12_05/historical-reproduction.md) |
| Historical Random Forest source failure | Authorized preserved source files, fitted Random Forest pipeline and historical split predictions | [Fitted-estimator diagnostic](../../reports/validation_2026_12_05/historical-rf-source-failure.md) |
| Historical threshold sensitivity | Same archived predictions, with thresholds selected on validation scores | [Sensitivity results and command](../../reports/validation_2026_12_05/historical-threshold-sensitivity.md) |
| Historical data and feature lineage | Authorized preserved merge, original sources, generator revisions, and canonical feature versions | [Data card](provenance-v1/data-card.md) · [Feature register](provenance-v1/feature-provenance-register.md) |
| Fresh-environment registry and scoring | Hash-pinned Windows CPython 3.11.9 wheels and a project-generated software fixture | [Installation and scoring command](local-model-scoring.md) |
| Independent ULB–Worldline methodology benchmark | Publicly available release under its published terms, a separately frozen policy, and the archived aggregate evidence | [Independent benchmark results and commands](../../reports/independent_ulb_2026_12_05/evaluation.md) |
| Extended ULB treatment study | Reacquired licensed ULB data, exposed chronological cohort, matched experiment protocol | [Treatment study](../../reports/ulb_consolidated_2026_12_05/treatment-study.md) |
| Independent Handbook simulation | Regenerated licensed simulator inputs, frozen chronology and capacity protocol | [Handbook evaluation and commands](../../reports/handbook_2026_12_05/evaluation.md) |
| Matched real issuer comparison | Complete aligned issuer admissions and mature fraud outcomes under the data holder’s approval | [Data availability and comparison method](issuer-control-comparison.md) |

Use a clean Git checkout and record `git rev-parse HEAD`, Python and package versions with any reproduction. The commands are intended to run from the repository root. Historical source rows, saved row-level predictions, models, and fitted preprocessing state require the access recorded for the corresponding source. Public ULB release acquisition and license details are in its benchmark report.

Run `python -B scripts/audit_dataset_provenance.py` to generate the base provenance JSON. Use it as `--prior-audit` with `python -B scripts/audit_feature_source_remediation.py --root . --prior-audit PATH`. The [supplemental provenance findings](provenance-v1/feature-provenance-register.md#supplemental-quantitative-audit) explain the source and feature checks. Neither audit fits a model.

## Evaluate the scoring implementation

Install the local scorer from the [pinned environment instructions](local-model-scoring.md). The teaching fixture and its two registered policies check exact artifact selection, constant score and distinct decisions under two thresholds. The fixture identifies implementation behavior. Fraud-effectiveness findings use the research analyses recorded above.

To run the repository tests in the project research runtime, set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1` and run `python -B -m unittest discover -s tests -v`. This is developer regression evidence. For an exact historical comparison, use the source and input hashes recorded in the relevant report. The [evaluation protocol](evaluation-protocol-v1.md) sets out the conditions for new independent scoring of an unchanged model.
