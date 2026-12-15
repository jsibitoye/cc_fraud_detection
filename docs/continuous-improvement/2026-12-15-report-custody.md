# Handbook report custody and comparison coverage — December 15, 2026

Base: 1bd68e79b8e03484d440a7892484d694ec3cf798, tree d1af645f61e4321d1e1a9bc2acb057600b1b8968. Owner: this continuation, branch work/continuous-improvement-report-custody-20261215. The prior verifier trusted the supplied report, including which arms to replay. A two-row synthetic fixture with one modeled arm and two ranking baselines reproduced successful partial replay when each of the three arms was removed and successful zero-comparison replay when all were removed. The freeze and prediction hashes remained unchanged.

The correction requires the report arm set to equal the frozen modeled arm set plus the two declared ranking baselines. It also supports an optional separately trusted report digest, computes it on the bounded bytes actually parsed, and records the actual digest and whether a supplied digest matched. Existing CLI invocations remain compatible but explicitly unanchored.

For the published review aggregate, the historical dashboard evidence manifest records SHA-256 2e0339ecc20d37e1175f27da51f15c3ad4bba44f82bd57f2c0668132316cda1c. Obtain and trust the pinned manifest independently before use; this is not the original unsuppressed aggregate digest in the historical report. Do not use the digest of the file under suspicion as its own trust anchor.

Example (authorized prediction path, published report and freeze, separately trusted published digest):
```sh
python -B -m scripts.verify_handbook_predictions --predictions PRIVATE_PREDICTIONS.npz --report reports/handbook_2026_12_05/benchmark-result.json --freeze reports/handbook_2026_12_05/freeze-manifest.json --report-sha256 2e0339ecc20d37e1175f27da51f15c3ad4bba44f82bd57f2c0668132316cda1c
```

## Local focused verification

The original verifier was reconstructed from the exact GitHub blob and verified with git hash-object: ae7dc360c022b96c05039bdb07e4ca9b975d2428. The local candidate blob was 5baa05871c2b9ea408d74d6cdb841ecba1f333a6 and the local regression test blob was 0f392a1abbb13b1a3a30b9506a069a7f79cb022d. Direct Git network access was unavailable. The isolated test directory therefore contained the exact target verifier and copied relevant functions from the current data/metric modules, not the complete checkout. Python 3.13.5 and NumPy 2.3.5; no dependency changes.

Command: python -B -m unittest -v test_handbook_report_binding (from the isolated directory). Baseline: five methods, four failed assertions for omitted arms and four errors involving the absent new interface. Candidate: five methods passed, exit 0, including mutation after hashing, wrong digest and size bound. The successful fixture recalculates 16 comparisons. Run the unchanged hosted Handbook workflow against the saved revision for full-module regression evidence; no hosted result or independent human assessment is claimed at this checkpoint.

## Boundaries

Matching a separately trusted digest binds the bytes, not the authority or truth of that trust record. Unanchored replay is not report authentication. Replaying selected metrics is not recalculating all scientific claims. No restricted data, model fitting, changed thresholds, altered cohort, deployment or adoption. The 256 MiB report snapshot bound is before parsing, and parser memory can exceed it.

Next: verify saved blobs and exact CI, then consider strict prediction schema validation without changing historical metrics or retuning. Official references: https://docs.python.org/3.11/library/hashlib.html and https://docs.github.com/en/rest/git/trees.
