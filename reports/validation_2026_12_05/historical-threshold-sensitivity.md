# Historical threshold sensitivity

December 5, 2026 · 25 matched model-family and feature-version pairs · 99,997 rows per partition

The archived SMOTE recipe had a mean fraud F1 advantage of 0.02406165 with a common score cutoff of 0.50. Selecting each recipe’s threshold on its saved validation predictions reduced the mean historical test difference to 0.00004835. With validation-selected thresholds, the SMOTE recipe had higher F1 in 11 of the 25 pairs. This is a descriptive comparison of the preserved recipes on previously inspected synthetic rows.

| Threshold policy | Pairs favoring the SMOTE recipe | Mean paired F1 difference | Range of paired differences |
| --- | ---: | ---: | ---: |
| Original archived defaults | 25 | 0.02406165 | 0.00048266 to 0.04930178 |
| Common threshold of 0.50 | 25 | 0.02406165 | 0.00048266 to 0.04930178 |
| Every distinct validation score considered | 11 | 0.00004835 | −0.00118327 to 0.00268277 |

The [historical grid replay](historical-reproduction.md) used 81 thresholds and found 12 pairs favoring the SMOTE recipe with a mean difference of 0.00017282. The sensitivity analysis considers every distinct score and breaks F1 ties by assigning fewer alerts. It applies the selected cutoff with `score >= threshold`. The archived files were checked against the preservation manifest, and each configuration used the same transaction IDs and labels in its validation or test partition. The partitions shared no transaction IDs.

The fits changed weighting and, for some model families, preprocessing across recipes. The 25 pairs share test rows and related model variants. The observed attenuation cannot isolate a sampling effect or establish practical equivalence. The [evaluation protocol](../../docs/research/evaluation-protocol-v1.md) identifies the controlled comparisons and independent cohort requirements.

Run `python -B -m scripts.reassess_historical_thresholds` from the repository root using the preserved predictions and Python 3.11.9 with NumPy 2.4.6, pandas 3.0.3 and scikit-learn 1.9.0. The output records thresholds, both arms’ operating points, and input hashes for every pair. The archived aggregate JSON has SHA-256 `031a59f2f53cbe23d845b793235dac6b08748e757b5f5e13e8c4b9758cd584a4`. [Code](../../scripts/reassess_historical_thresholds.py) · [Threshold tests](../../tests/test_historical_threshold_sensitivity.py).
