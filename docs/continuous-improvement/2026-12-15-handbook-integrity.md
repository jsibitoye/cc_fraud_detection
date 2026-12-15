# Handbook input integrity, 2026-12-15

The original runner could report a verified source digest while evaluating different labels. A controlled change to one synthetic transaction raised the final fraud count from 21 to 22. Restoring the original gzip CSV immediately after parsing left the file, evaluation context and audit with the original SHA-256 and byte count. Checking the path again at the end would have missed this change.

This local checkpoint uses `jsibitoye/cc_fraud_detection` at commit `5024f71ae5f01efa258f87eb3ed613b56696e813`, tree `80b6f9c2034025a3c3206476267e615bd7f49c6b`. The proposed branch is `work/continuous-improvement-handbook-integrity-20261215`. Hosted execution and integration remain pending at this checkpoint.

## What changed

Each freeze or evaluation invocation copies the source in 1 MiB chunks, closes it, and verifies the completed immutable bytes against the approved SHA-256. The header, predictors and outcomes use separate streams over those same bytes. The source audit takes its digest and size from that verified context. Evaluation also compares the recorded byte count against the freeze.

The internal predictor and outcome readers now take bytes. The command line still takes paths. The CSV reader recognizes the [generated gzip format](../research/handbook-data-card.md) by its signature and also accepts plain CSV. Freeze still selects only predictor fields and reads outcome columns for rows before elapsed day 140. Copying the raw file includes the encoded final bytes, as does hashing it. The final label columns for those rows are first materialized during evaluation, after the split, models and scores have been checked and the final-access receipt has been written.

The evaluation runner parses freeze JSON, split NPZ and each score NPY from its corresponding verified copy. The prediction checker does the same for the policy manifest and predictions NPZ. NumPy keeps `allow_pickle=False`. The runner still recomputes eligible indices, checks vector dimensions and ranges, and hashes model files without deserializing them.

The 256 MiB limit applies **per input snapshot**, before decompression. The documented source is 33,494,931 bytes. The [historical evaluation](../../reports/handbook_2026_12_05/evaluation.md) records 106,141,571 bytes for its entire private output directory. Source bytes remain in memory until outcomes are read. There is no temporary dataset copy on disk. Expanded arrays, parser buffers and total process memory can exceed an individual snapshot's size. The existing 8 GiB memory, 5 GiB disk and 30-minute worker limits are unchanged. No full-size resource measurement was made for this change.

## Evidence

The [fixture](../../tests/test_handbook_integrity.py) uses one synthetic transaction per day for 183 days, all 16 modeled arm names with constructed scores, and two ranking baselines. It overrides the expected row count, dependency inventory and Windows memory reporting. The development test stops before feature construction or fitting. Evaluation uses the production readers, feature builder, metrics, prediction writer and audit. File changes are injected synchronously at specific read boundaries, without scheduler timing assumptions.

| Intervention | Original behavior | Corrected behavior |
| --- | --- | --- |
| Change the development label on day 2 | 1 | 0 |
| Temporarily change the final label on day 140 | 22 final positives | 21 final positives |
| Change day 140's amount after the first source read | 999 | 141 |
| Reverse the first score array after verification read | First score 0.9 | First score 0.1 |
| Change the first validation threshold to 0.99 | 0 alerts | 22 alerts |

| Local check | Observed result | Raw output |
| --- | --- | --- |
| Unmodified main with the first six new tests and five existing tests | Exactly five failed assertions, six passes, exit 1 | [baseline.log](2026-12-15-handbook-integrity/baseline.log) |
| Pinned main with the five final race tests | All five expected assertion failures reproduced, helper exit 0 | [baseline-negative-control.log](2026-12-15-handbook-integrity/baseline-negative-control.log) |
| Corrected Handbook suite | 17 passes, zero failures, errors or skips, exit 0 | [candidate.log](2026-12-15-handbook-integrity/candidate.log) |

Additional tests cover split replacement, re-signed but inconsistent splits, code and length mismatches, pre-existing changes before label access, gzip and plain CSV with invalid final labels, snapshot bounds and a changed final byte across chunks. Independent replay rechecks 122 synthetic comparisons even when policy or prediction paths change after reading. Pre-existing changes to either input fail verification.

The [local runtime](2026-12-15-handbook-integrity/runtime.log) used Linux CPython 3.11.18 with NumPy 2.4.6, pandas 3.0.3, SciPy 1.17.1 and scikit-learn 1.9.0. Run from the checkout with that environment. Evaluation hashes in logs vary with run timestamps.

```bash
python -B -m scripts.verify_handbook_snapshot_regression
python -B -m unittest discover -s tests -p 'test_handbook*.py' -v
```

The [negative control](../../scripts/verify_handbook_snapshot_regression.py) reads eight exact historical files from Git into an isolated temporary directory. It requires the five named assertion failures and rejects unexpected errors or skips. The [read-only workflow](../../.github/workflows/handbook-integrity.yml) runs both commands on Ubuntu 24.04 and Windows 2025. Its checks use synthetic inputs only.

## Limits on interpretation

The caller must supply trusted source and freeze digests. The replay checker trusts its supplied report. The change binds parsing to verified bytes, without authenticating a replacement report, controlling concurrent writers during artifact creation, or protecting a modified execution environment. The protocol, implementation file list and historical records remain untouched. Updated scripts naturally have new hashes. Historical frozen runs require their recorded code versions and do not acquire these guarantees retroactively.

This AI-assisted engineering check used no real transactions, trained models or private archived predictions. It did not rerun the full Windows experiment or establish any change in fraud-detection effectiveness, deployment or adoption.

## Technical references

- Python 3.11 [in-memory binary streams](https://docs.python.org/3.11/library/io.html#io.BytesIO) and [hashing bytes](https://docs.python.org/3.11/library/hashlib.html).
- pandas 3.0 [CSV file-like inputs, compression, column and row selection](https://pandas.pydata.org/pandas-docs/version/3.0/reference/api/pandas.read_csv.html) and NumPy 2.4 [binary streams, NPZ closure and pickle controls](https://numpy.org/doc/2.4/reference/generated/numpy.load.html).
- Git [object inspection](https://git-scm.com/docs/git-show), GitHub [hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), [checkout](https://github.com/actions/checkout) and [setup-python](https://github.com/actions/setup-python).
