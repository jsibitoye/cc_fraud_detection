# Handbook prediction archive structural preflight — December 15, 2026

Base 61e198cf2503f3b05b12468aeca668d5b837efae; base tree 30c0aefe6a99641f9784919f5302eb2b3ca8b338 (see Git commit object for authoritative tree). Owner: this continuation, isolated branch work/continuous-improvement-prediction-archive-20261215.

## Problem and boundary

The exact previous replay module (Git blob 6111c66e9f24ed447f85ccef9a0011bbc765f0cb) accepted an archive with a duplicated model member or an unlisted member when all hashes and recalculated metrics matched. NumPy ZIP name lookup is not a canonical member-set assertion. The earlier snapshot limit constrained compressed input bytes, not declared expansion or array dimensions before loading.

Add a preflight of the verified immutable NPZ bytes. Require one member per expected numeric vector, with the producer's scenario vector permitted but optional for legacy synthetic fixtures. Reject duplicate/unexpected/missing members, path aliases, unsupported ZIP methods/encryption, malformed NPY headers, unexpected dtype/shape/declared member lengths, over 64 score arms, rows outside 1..SOURCE_ROWS, and aggregate declared expanded size above 256 MiB. Supported numeric NPY versions are 1.0 and 2.0 and item sizes 1..8 bytes. The replay still uses allow_pickle=False. This is not a general ZIP sandbox; parsing the bounded compressed input and central directory takes memory, unused scenario contents are not semantically evaluated, and this check does not authenticate a report or establish provenance, scientific effectiveness or new model results. Historical public aggregate has 412,221 rows and 18 score arms; with the four metadata vectors at eight bytes each this represents 72,550,896 array payload bytes. This is a compatibility calculation, not a read of the restricted archive.

## Local reproduction

Python 3.13.5 / NumPy 2.3.5. Isolated partial materialization used the exact baseline replay blob with the unchanged relevant data/metric functions and constants reconstructed from source; no full checkout, restricted dataset or historical model. Run python -B -m unittest discover -s tests -p test_handbook_prediction_archive.py -v. Baseline: nine methods, two failed assertions in the integrated replay test (duplicate model.npy and unlisted.npy accepted). Candidate: nine methods passed, including 16 expected comparisons in the valid synthetic replay. Other tests check malformed ZIP, row/size limits, large declared shape, surplus/truncated vector, invalid shape/type and stored/deflated compatibility. The synthetic report digest is derived from the fixture, not independent provenance.

Local candidate Git blobs: verifier d3ff4283e316c654e66784c18c5b42dd530fcbf7; helper 1326013317aa6f41c1a7ff120f91cde09f087283; tests f3bd6817e6f901090ac562fee848e1856f571098. Exact full Linux/Windows CI and scanner status remain separate. No historical source, predictions, evaluation policy, dashboard or model changed.

References: https://numpy.org/doc/stable/reference/generated/numpy.load.html and https://docs.python.org/3/library/zipfile.html. Next: verify the published blobs/tree and full CI; merge only after the applicable qualification checks. The local workbench and public dashboard are unchanged by this offline verifier correction.
