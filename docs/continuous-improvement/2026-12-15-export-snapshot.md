# Review export snapshot consistency

## Scope and baseline

- Baseline: `f6b750e7be9c2f365fb0f80360e9b1c27d490323`.
- Candidate branch: `work/continuous-improvement-export-snapshot-20261215`.
- Affected behavior: aggregate human-review exports from the local workbench.
- Priority: ensure an exported assessment represents a real committed review
  state before relying on its digest or sending it for evaluation.

The previous exporter queried current dispositions and the total review-event
count separately. Under PostgreSQL's default READ COMMITTED isolation, a review
committed between those statements can produce an old disposition with a new
event count. The shared dataset authorization lock permits concurrent reviews.

## Change

One SQL statement now calculates both aggregates from the same snapshot. The
export schema, verdict ordering, canonical JSON digest, authorization scope lock,
and audit transaction are preserved. The unchanged release identifier was moved
to a lightweight module; `scoring.DATASET_ID` remains importable. Storage checks
therefore require no training packages or model artifacts.

Five real-PostgreSQL tests cover the concurrent commit, empty review history,
multiple revisions, another dataset, and revoked authorization. The concurrency
test uses two connections and commits an actual competing review after the first
review query has produced its result. Test connections explicitly use READ
COMMITTED so a stronger database default cannot hide the baseline defect.

The focused CI workflow uses the existing pinned PostgreSQL 17.12 image and
psycopg 3.3.9. It extracts the exact old export method from the baseline Git
revision and requires that method to fail the same snapshot assertion before
testing the corrected implementation. The method is not reimplemented as a
mock or supplied with fictional database responses.

## Verification at preparation time

Local environment: isolated CPython 3.11.18, psycopg/psycopg-binary 3.3.9 and
pgserver 0.1.4, with no training dependencies installed.

| Check | Observed result |
| --- | --- |
| `python -m compileall -q reviewer_app/dataset.py reviewer_app/storage.py reviewer_app/scoring.py reviewer_app/tests/test_storage.py scripts/verify_export_snapshot_regression.py` | Passed |
| `git diff --check` | Passed |
| `python -m unittest reviewer_app.tests.test_storage -v` without a database URL | Explicit class-level skip; zero database tests executed |
| Attempt to initialize an isolated local PostgreSQL with pgserver | Blocked before server startup: socket creation returned `PermissionError: [Errno 1] Operation not permitted` |
| Hosted baseline reproduction and corrected database suite | Pending execution; no database pass is claimed in this checkpoint |

The existing scoring and browser suites were not rerun. No benchmark was
retrained, model changed, holdout reused for tuning, source data transferred,
or production deployment performed by this change.

## Next step

Inspect the hosted workflow's baseline assertion and all five corrected tests.
If they pass, preserve the tested commit and run URL and review the change before
merging. Subsequent storage work should investigate remaining read consistency
boundaries and verify revocation behavior without weakening access checks.

## Documentation consulted

- [PostgreSQL 17 transaction isolation](https://www.postgresql.org/docs/17/transaction-iso.html)
- [PostgreSQL 17 aggregate functions](https://www.postgresql.org/docs/17/functions-aggregate.html)
- [Psycopg transaction management](https://www.psycopg.org/psycopg3/docs/basic/transactions.html)
- [GitHub PostgreSQL service containers](https://docs.github.com/en/actions/tutorials/use-containerized-services/create-postgresql-service-containers)
- [actions/checkout at the selected v6 commit](https://github.com/actions/checkout/tree/d23441a48e516b6c34aea4fa41551a30e30af803)
- [actions/setup-python at the selected v6 commit](https://github.com/actions/setup-python/tree/ece7cb06caefa5fff74198d8649806c4678c61a1)

Implementation and this verification record were prepared with AI assistance.
