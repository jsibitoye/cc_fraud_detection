# ULB verified-source integrity — 2026-12-15

## Baseline and scope

- Repository: `jsibitoye/cc_fraud_detection`.
- Base commit: `da200ec06af04ffe4370fff34db1bba4c1b3b7fd`.
- Base tree: `f56af890e9d57d88f5255434ccc377856c4d11f2`.
- Intended publication branch: `work/continuous-improvement-ulb-source-integrity-20261215`.
- Status at this checkpoint: implemented and verified locally; hosted execution of the published candidate remains required.

The original `_verified_source` hashed a source file and rewound the same handle for pandas. That handle did not prevent another writer from editing the file in place after verification. Two synthetic reproductions changed row 102's predictor from 102 to 902, or its label from 0 to 1, while the reader still reported the original source digest. The writer restored the original bytes after parsing. The predictor reproduction also retained identical cohort metadata, so checking the original file again after parsing would not establish which bytes had been parsed.

## Change

The reader now copies into a private `TemporaryFile`, closes the original source, hashes the completed copy, rewinds it, and yields that same snapshot for parsing. Copying uses a positive 1 MiB buffer rather than loading the entire source into another in-memory buffer. Temporary-file contexts own cleanup, including exception paths and an explicit early close by the caller. A source edit during copying is accepted only if the resulting snapshot still matches the declared digest.

CSV column selection, numeric dtypes, row identity, duplicate exclusion, chronological partitions and delayed label parsing are unchanged. Each predictor or later label read independently verifies its source snapshot. Raw source bytes now also occupy temporary storage of approximately one source-file size per active read; the snapshot is discarded after that read. The source's handling terms still apply to that temporary storage.

Historical models, manifests, protocol files, input hashes, thresholds and reported results were not modified. `scripts/run_ulb_treatments.py` includes this module in `PINNED_CODE`; historical frozen reproductions must use their recorded source revision. The code fingerprint for a new checkout changes naturally with this fix. Old fingerprints must not be refreshed to make a new checkout appear to reproduce the old implementation, and old results do not gain this protection retroactively.

## Executed validation

Local environment: Linux, CPython **3.11.18**, numpy **2.4.6**, pandas **3.0.3**. The numerical-library versions match the project's pins. This is not the complete archived Windows CPython 3.11.9 model environment. The executable was `/workspace/scratch/8a6df2518847/fraud_ulb_runtime/bin/python`; commands ran from `/workspace/scratch/8a6df2518847/fraud_cycle_three`.

| Check | Observed result | Raw output |
| --- | --- | --- |
| Original reader, original four tests plus two race tests | 6 methods: 4 passed, exactly 2 verified-byte assertion failures; 0 errors/skips; exit 1 | [baseline.log](2026-12-15-source-integrity/baseline.log) |
| Exact original reader substituted into the final race harness | Exactly the 2 expected final AssertionErrors; 0 errors/skips; helper exit 0 | [baseline-negative-control.log](2026-12-15-source-integrity/baseline-negative-control.log) |
| Corrected reader, final focused suite | 9 methods passed; 0 errors/skips; exit 0 | [candidate.log](2026-12-15-source-integrity/candidate.log) |

The baseline file was extracted with:

```bash
git show da200ec06af04ffe4370fff34db1bba4c1b3b7fd:research_pipeline/ulb_benchmark.py > /workspace/scratch/8a6df2518847/fraud_ulb_baseline.py
```

Its SHA-256 is `5a2bd0460000a4adc26035228053a0b90773c34e0319aad86fe28f6036807b22`. The helper rejects a different source digest before substituting only the original `_verified_source` function. It requires both specific assertion failures, rather than treating an import error, thread timeout, skip or arbitrary process failure as proof of the defect.

The executed test commands were:

```bash
/workspace/scratch/8a6df2518847/fraud_ulb_runtime/bin/python -B -m scripts.verify_ulb_snapshot_regression /workspace/scratch/8a6df2518847/fraud_ulb_baseline.py
/workspace/scratch/8a6df2518847/fraud_ulb_runtime/bin/python -B -m unittest discover -s tests -p test_ulb_benchmark.py -v
```

Both race tests use a real writer thread, verify the changed source bytes at the controlled parser boundary, call the real pandas reader, and verify restoration. The original six-method baseline log predates that explicit boundary assertion; the negative-control log uses the strengthened final race harness. Additional checks reject a mixed snapshot even after the source is restored before hashing; verify private POSIX permissions, noninheritable descriptors and source-handle closure; and verify cleanup on early exit, caller close/failure, checksum/schema rejection, an actual pandas `ParserError`, and injected copy/hash failures. Copy/hash failure injection tests resource ownership; it does not simulate an actual failing operating-system write. Existing tests continue to cover withheld final/unmatured labels, chronology, ties, duplicates and physical row alignment.

No real dataset was acquired, altered or scored. No model was loaded, trained or retuned. The full model/research suite and Windows behavior were not tested in this cycle. These results establish the synthetic reader contract and do not establish fraud-effectiveness gains.

## Hosted check and next step

The focused [workflow](../../.github/workflows/ulb-source-integrity.yml) uses the repository's pinned checkout/setup-python actions, read-only repository permission, Python 3.11, numpy 2.4.6 and pandas 3.0.3. It runs the same frozen-baseline check and corrected suite on `ubuntu-24.04` and `windows-2025`, with an explicit Bash shell. Windows validation is necessary because Python 3.11 uses `NamedTemporaryFile` semantics there, including different naming and deletion behavior. Both hosted jobs, including the Windows check, remain pending at this local checkpoint. It uses no data downloads, models, services, secrets or artifact uploads. Record the published commit and observed hosted results before integration; do not treat the local results as a hosted pass.

## Primary references consulted

- Python 3.11: [TemporaryFile and temporary storage](https://docs.python.org/3.11/library/tempfile.html), [context manager exception/cleanup behavior](https://docs.python.org/3.11/library/contextlib.html#contextlib.contextmanager), [bounded copying](https://docs.python.org/3.11/library/shutil.html#shutil.copyfileobj), [file_digest stream behavior](https://docs.python.org/3.11/library/hashlib.html#hashlib.file_digest).
- pandas 3.0: [file-like CSV inputs and selected columns](https://pandas.pydata.org/pandas-docs/version/3.0/reference/api/pandas.read_csv.html), [ParserError](https://pandas.pydata.org/pandas-docs/version/3.0/reference/api/pandas.errors.ParserError.html).
- GitHub Actions: [workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax), [supported hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners), [Windows 2025 image and Bash availability](https://github.com/actions/runner-images/blob/main/images/windows/Windows2025-Readme.md), [checkout](https://github.com/actions/checkout), [setup-python](https://github.com/actions/setup-python).

AI-assisted implementation and technical verification. A separate AI reviewer inspected the implementation, tests and CI configuration. This is internal technical review and synthetic regression evidence, not independent empirical validation or external adoption.
