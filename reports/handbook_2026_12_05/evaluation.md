# Temporal fraud detection on the Fraud Detection Handbook simulation

December 5, 2026. The locked 43-day evaluation contained **412,221 simulated transactions and 3,673 fraud labels**. At 50 transaction reviews per day, the Random Forest using prior-day history identified **1,025 fraud-labeled transactions** and the amount-first rule identified **875**, each using **2,150** review slots. Results evaluate synthetic scenario generalization from earlier to later simulator days. [Data card](../../docs/research/handbook-data-card.md) · [Frozen protocol](../../docs/research/handbook-benchmark-protocol.md).

## Equal-capacity review

| Ranking policy | Fraud found | False alerts | Fraud missed | True negatives | Precision | Recall | Whole-period average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amount first | 875 | 1,275 | 2,798 | 407,273 | 40.70% | 23.82% | 0.2520 |
| Logistic, amount and time (B/D) | 863 | 1,287 | 2,810 | 407,261 | 40.14% | 23.50% | 0.2411 |
| Logistic, prior-day history (E) | 825 | 1,325 | 2,848 | 407,223 | 38.37% | 22.46% | 0.1705 |
| Decision Tree, E | 861 | 1,289 | 2,812 | 407,259 | 40.05% | 23.44% | 0.2376 |
| Random Forest, E | 1,025 | 1,125 | 2,648 | 407,423 | 47.67% | 27.91% | 0.2888 |
| XGBoost, E | 1,005 | 1,145 | 2,668 | 407,403 | 46.74% | 27.36% | 0.2801 |
| CatBoost, E | 979 | 1,171 | 2,694 | 407,377 | 45.53% | 26.65% | 0.2568 |
| Random selection, analytical expectation | 19.16 | 2,130.84 | 3,653.84 | 406,417.16 | 0.89% | 0.52% | — |

Models receive identical eligible rows and each daily queue uses a fixed work unit. A 50-slot queue represents 5.22 reviews per 1,000 transactions for this evaluation cohort. Logistic regression trained on amount alone selected the exact same queue as amount-first. The logistic history ablation found 38 fewer fraud-labeled transactions than its amount-and-time counterpart. The paired seven-day block sensitivity interval was −89 to +24.05 detections. The 16 fitted policies and alternative review capacities, including 25, 100 and 200 reviews per day, are in the aggregate record. [Benchmark results](benchmark-result.json).

Of the 3,673 final frauds, 226 carry the final amount-rule code, 2,329 the simulated terminal-compromise code and 1,118 the customer-compromise code. At 50 reviews per day, forest selection contained 226, 8 and 791 from these groups, respectively. Amount-first captured 226, 9 and 640. Most of the incremental forest detections therefore came from the customer-compromise scenario. This analysis relies on final scenario codes, which can overwrite earlier rule assignments. The selected forest transactions carried 337,072.31 simulation units of fraud-labeled amount. [Scenario outcomes and generated field rules](../../docs/research/handbook-data-card.md).

The separate daily customer queue found fraud on 847 customer-days for the forest and 727 for the amount-first rule at 2,150 customer reviews each. A streaming simulation used the fixed forest validation threshold and queued the first 50 qualifying arrivals each day. It produced 1,493 reviews and 969 detections, because some qualifying events were concentrated in windows whose capacity filled while other days had unused slots. The end-of-day batch, customer queue and streaming simulation use distinct decision procedures and reported work units. [Capacity and timing protocol](../../docs/research/handbook-benchmark-protocol.md).

## Threshold tuning and oversampling

| Logistic comparison | Oversampling F1 difference at 0.50 | Difference with per-arm validation thresholds | Change in relative F1 advantage |
| --- | ---: | ---: | ---: |
| B/D numeric SMOTE vs unweighted | 0.0000 | −0.0389 | −0.0389 |
| B/D random oversampling vs unweighted | 0.0000 | −0.0454 | −0.0454 |
| E random oversampling vs unweighted, seed 1701 | −0.0167 | −0.0646 | −0.0479 |
| E random oversampling vs unweighted, seed 1703 | −0.0229 | −0.0469 | −0.0240 |
| E random oversampling vs unweighted, seed 1704 | −0.0383 | −0.0813 | −0.0430 |

All three B/D arms issued zero alerts at 0.50 after calibration, producing equal zero F1. At validation-selected thresholds, the unweighted B/D model reached 0.3300 F1, compared with 0.2911 under numeric SMOTE and 0.2846 under random oversampling. The unweighted E arm already led at 0.50, and its lead increased after tuning in each seed. For the primary E pair, the attenuation statistic defined in the protocol was +0.0479 F1 with a sensitivity interval of +0.0367 to +0.0595. The initial oversampling F1 differences were zero or negative throughout this experiment. [Paired contrast definitions and uncertainty](benchmark-result.json).

Only seven consecutive calendar blocks contribute to the uncertainty calculation, and compromised terminals can affect up to 28 days. Customer identities recur across roles. Treat the intervals as sensitivity estimates under the chosen block structure. The amount-based generator and the weak terminal-compromise detection constrain generalization claims. The prior ULB comparison measures a separately trained model on short anonymized real-card sequences, and issuer-policy replay remains a separate operational question.

![Daily fraud prevalence, precision–recall, review-budget capture and calibration plots for the Handbook simulation](benchmark-figure.png)

## Reproduce and verify artifacts

Use the hash-pinned Windows AMD64 research environment with Python 3.11.9. The 22 bounded estimator fits and 16 sigmoid calibrations completed in 24.20 seconds at the workstation’s enforced one-CPU job affinity. Frozen evaluation and the full source audit took 34.17 seconds. The higher measured worker peak was 1,073,573,888 bytes and final private run outputs used 106,141,571 bytes. The forest’s model-only one-row p95 was 2.60 ms in 12 warm trials and its mean 256-row throughput was 83,184 rows/s. These timings exclude feature construction, I/O and application overhead. The completed freeze and evaluation manifests record all individual artifact hashes and model-only timings. [Freeze and model artifact inventory](freeze-manifest.json) · [Source audit](source-audit.json).

The following commands run from the repository root. Choose fresh paths under the private `cc_fraud_detection_evidence` sibling directory. Run the first two stages before the final labels are read by the evaluation command. Regeneration downloads the pinned notebook when no local verified copy is provided. The freeze command prints its digest for the evaluation command.

```powershell
$evidence = (Resolve-Path '..\cc_fraud_detection_evidence').Path
$source = Join-Path $evidence 'handbook-reviewer-source'
$output = Join-Path $evidence 'handbook-reviewer-run'
$sourceHash = 'e66b7e36b75081cbc2233b509859da10b5b467e83982f7eab85ab598d447b509'
python -B -m scripts.regenerate_handbook_dataset --output $source
python -B -m scripts.handbook_benchmark freeze --source (Join-Path $source 'handbook.csv.gz') --source-sha256 $sourceHash --output $output
$freezeHash = (Get-FileHash -LiteralPath (Join-Path $output 'freeze.json') -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m scripts.handbook_benchmark evaluate --source (Join-Path $source 'handbook.csv.gz') --source-sha256 $sourceHash --output $output --freeze-sha256 $freezeHash
```

A faster replay uses the private `evaluation-predictions.npz` from the authorized local evidence holder. It confirms 154 queue and threshold comparisons against the exact aggregate and freeze files without fitting a model or loading serialized estimators. The row-level archive is necessary only for this workflow. Regeneration is available without receiving private data. The named `run-02` freeze digest is `ac755b015f1516dd637f4e936618f9403538139a63d4271c6194e3cd44593f9c`; original unsuppressed aggregate SHA-256 is `b3c994c772b8eaa5b535a63c80616b07c831ea94cc979d0cfa7f22e92d2696db`; private prediction SHA-256 is `47ab72c77a7e86ca3c902f1afc83fb0e2490798b1e2d2e268da7881fd9c4026e`. [Inexpensive verification command](../../scripts/verify_handbook_predictions.py).

The same 154 comparisons and the five targeted benchmark tests passed in the fresh hash-pinned research environment. The cold replay receipt SHA-256 is `303297bedcb00ef3d17c0df969accb4d996f0de88acc6d0716ef35468699327b`.

```powershell
python -B -m scripts.verify_handbook_predictions --predictions $authorizedPredictionPath --report reports/handbook_2026_12_05/benchmark-result.json --freeze reports/handbook_2026_12_05/freeze-manifest.json
```

The public JSON suppresses mean scores and label rates in calibration bins that contain one observation. Bin counts, performance metrics and queue comparisons retain their original values.
