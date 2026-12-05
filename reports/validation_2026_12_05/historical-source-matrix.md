# Source-specific comparison of historical model configurations

December 5, 2026 · Preserved synthetic study

The retrospective comparison covers 50 archived configurations across five model families, five feature versions and two historical imbalance recipes. It checks all 100 prediction files against the preservation manifest, reconciles archived labels with the canonical dataset and maps the historical test rows to the two verified source populations. It compares a common cutoff of 0.50 with per-arm cutoffs selected from archived validation scores. No model was fitted.

| Source | Test transactions | Fraud labels | ROC-AUC across 50 configurations | Configurations that found zero frauds after threshold selection |
| --- | ---: | ---: | ---: | ---: |
| Original v3 | 49,937 | 2,536 | 0.4881–0.5083 | 43 |
| Recovered original v4 | 50,060 | 9,964 | 0.9777–0.9967 | 0 |

| Source | Mean paired F1 difference, SMOTE recipe minus comparison, at 0.50 | Mean paired F1 difference after threshold selection |
| --- | ---: | ---: |
| Original v3 | −0.00154045 | −0.00015771 |
| Recovered original v4 | 0.03206680 | 0.00009032 |

The source gap persists across all five model families and the stored feature configurations. It includes the earliest feature version, which precedes the explicit synthetic risk indicators. The five historical versions introduce multiple changes, and the imbalance recipes also differ in weighting and some preprocessing. These comparisons therefore establish the extent of source dependence in the original research. The [fitted Random Forest diagnostic](historical-rf-source-failure.md) examines individual mechanisms; a controlled refit on authorized alternative data provides a different estimate.

Run `python -B -m scripts.historical_source_matrix --prior-audit path/to/base-provenance.json` with the preserved source files and prediction archives. The [reproduction guide](../../docs/research/reproduction.md) describes the prerequisite audit. The aggregate output SHA-256 is `f8ad80d6b1102ecd18b328acb870e100589a3962b49c6e2705ddd49bc378275e`. The complete output contains confusion matrices, false-positive and false-negative rates, precision, recall, F1, average precision and workload by source, family, feature version and treatment.
