# Synthetic timing pilot

This pilot measures how long the proposed evaluation takes and checks that its development split, preprocessing, resampling and calibration run in the intended order. It generates records locally with declared seeds. Two feature sets, five estimator families and two imbalance treatments produce 20 cells. Each cell fits two estimators on group-disjoint development folds, refits on the development fit partition and fits a calibrator on the separate calibration partition. Validation is used to check scoring mechanics. Independent evaluation remains a separate milestone. [Evaluation protocol](evaluation-protocol-v1.md).

Run from the checkout on Windows with the existing research environment. Set `$evidenceRoot` to the sibling `cc_fraud_detection_evidence` directory. Both output directory names must be new.

```powershell
$probe = Join-Path $evidenceRoot 'synthetic-timing-preflight-001'
$run = Join-Path $evidenceRoot 'synthetic-timing-run-001'
.\.venv\Scripts\python.exe -B -m scripts.run_synthetic_timing_pilot --check-enforcement --output $probe
.\.venv\Scripts\python.exe -B -m scripts.run_synthetic_timing_pilot --rows 10000 --output $run
```

The Windows worker joins a Job Object before fitting. The worker uses one CPU affinity, a single native thread per pool, an 8 GiB job commit limit and a working-set cap. The launcher applies elapsed time and disk stop checks, keeps a reserve for final checkpointing, and preserves completed or failed cell reports. The output contains cohort and split digests, aggregate validation mechanics, resource measurements and run receipts. Trained estimator files and transaction-level records are unnecessary for this timing check.
