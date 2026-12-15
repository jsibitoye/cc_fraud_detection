# Fraud Review Workbench

The workbench supports local investigation of the original ULB / Worldline benchmark. It uses FastAPI, PostgreSQL and React with a static Vite build served from the same loopback origin. PostgreSQL stores the authorized release receipt, frozen scores, queue ranks, structured decisions and audit events. The investigation view reads the original final partition and never runs a training job.

For a neutral evaluation brief, release references and exact artifact preflight, start with the [independent evaluation guide](../docs/research/independent-review.md). The public static dashboard does not provide this local model or its artifacts. Verify authorization and use a clean, isolated reviewer environment; do not consider installation or independent verification complete until the tests actually execute.

## Install and run

Use the project checkout, CPython 3.11.9 for Windows AMD64, Node.js 24.14.0, npm and a local Linux-container Docker engine. The Python lock files pin the exact compatible wheel hashes. The frontend is installed from the npm lockfile. Docker Compose pins the PostgreSQL 17.12 image digest and gives the application a database owner role without PostgreSQL superuser permissions.

From the checkout root, set your paths and run the script. The workbench requires the original four-file `run-cd9905c` artifact set containing `freeze.json`, `catboost.cbm`, `linear-and-calibration.json`, and `validation.json`. A reviewer needs an authorized local copy of those exact files. The model SHA-256 is `24f8fd9da3ed556ef95de73bb687dcc8fdfb6eb42997d6960137aef1de770ff8`. The application pins the freeze manifest SHA-256 `08e73250b6e05a50ce0d91e8950f1fc0a66795be88134e09be6a618f04c75e61` before verifying the artifacts and runtime. Independently fitting under the public protocol can reproduce the research methods. It creates a new timestamped manifest and therefore does not satisfy this application's artifact pin.

```powershell
$private = 'C:\path\outside-checkout\fraud-review-local'
$frozen = 'C:\path\to\authorized\run-cd9905c'
$source = 'C:\path\to\authorized\creditcard.csv'
$historical = 'C:\path\to\historical-v5-rf-source-diagnostic-v2.json'
.\reviewer_app\start-reviewer.ps1 -Install -PrivateRoot $private -ArtifactRoot $frozen -Source $source -Historical $historical
```

The documented `creditcard.csv` SHA-256 is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. `-Source` configures an authorized local import. Omit it to use the bounded CSV upload when you have the same release. Omit `-Historical` if the optional verified aggregate diagnostics receipt is unavailable. The binary and raw source files remain outside Git. Stop the foreground server with Ctrl+C and rerun without `-Install` to reuse the installed environment. The database volume retains recorded decisions. Choose another `-Project`, `-PrivateRoot`, `-Port`, and `-DatabasePort` to establish an isolated workspace.

Open `http://127.0.0.1:8765`. The startup script creates two role access keys in `access-keys.json` under the private directory and prints only the file path. The operator can import, revoke access and export aggregate evidence. The reviewer can inspect the queue and add structured review decisions. Keep the database credentials and the operator key private. Share access keys only through the authorized evaluation channel. Browser sessions live in process memory and expire after eight hours. The API requires an absolute loopback origin for mutations and sends protected responses with `Cache-Control: no-store`.

## Review workflow

1. Sign in as the operator, open **Datasets**, and import the verified release. The checksum, size, schema, label domain, and original cohort digest must match. A committed import contains 42,439 scored final rows. The workbench retains metadata and scores, with masked PCA predictors stored locally only for selected cases.
2. Open **Review queue**. The policy allocates five reviews per 1,000 eligible transactions inside each elapsed-time hour and rounds down. Window ranks use score descending, then elapsed time and the source row index. The review screen shows the actual boundary score, rank, model hash, input fingerprint and the five largest CatBoost SHAP contributions in additive raw-margin units. Anonymization prevents mapping PCA components to business events. The recorded queue has 209 reviews across the six evaluation windows.
3. Choose a disposition and structured reason. The benchmark label is displayed after the first decision. Subsequent updates append a revision and reject stale writes. The separate validation F1 threshold and its retrospective sensitivity table appear under **Research results**. The primary review queue always uses the frozen rank and hourly capacity policy.
4. Open **Exports** as the operator and download an aggregate assessment JSON. The canonical content SHA-256 uses Python's sorted-key, compact JSON encoding on the `assessment` object. Exports include source hashes, model and preprocessing hashes, dataset quality, benchmark metrics, and aggregate human-review counts. They exclude individual cases, source rows, PCA values, artifacts, and secrets.
5. **Revoke access** ends case access and export through the application while retaining the audit history. Use a fresh private workspace for a new review. This local scope uses one independently sourced dataset, and it exposes no payment intervention actions.

## Verification

### Storage regressions without model artifacts

The export summary uses one PostgreSQL statement so a concurrent review cannot
combine current dispositions from one snapshot with an event count from another.
The JSON schema and canonical digest format remain `reviewer-aggregate-export-v1`.

For storage-only checks, install `psycopg[binary]==3.3.9` and set
`REVIEWER_TEST_DATABASE_URL` to a disposable PostgreSQL database where the test
role can create schemas. Run:

```text
python -m unittest reviewer_app.tests.test_storage -v
```

These tests create synthetic records in a unique schema and drop only that
schema afterward. They cover concurrent commits, revision totals, deterministic
exports and digests, dataset scope, and revoked access. They need no CSV, model
artifacts, or scoring dependencies. Without the explicit test database URL the
suite reports a skip; that is not a successful database verification.

The `Reviewer storage` GitHub Actions workflow supplies PostgreSQL 17.12. It
first requires the concurrency test to detect the original export defect from
the recorded baseline, then runs the corrected storage tests.

### Case selection without model artifacts

From `reviewer_app/web`, run:

```text
npm ci --ignore-scripts --no-audit --no-fund
npm run test:ui
```

The command builds the actual interface and runs nine DOM regressions with
synthetic API responses. They exercise delayed case reads and review writes,
closing and reopening cases, per-case status, normal revision updates, and
queue refresh after a saved review. A completed write updates the queue without
reopening a closed case or replacing a newer selection. These checks use jsdom
and do not require a server, database, model, CSV, or access keys. They verify
interaction state; the separate browser workflow below verifies the running
application. The `Reviewer UI` workflow runs these checks with Node.js 24.14.0.

### Scoring and browser workflow

```powershell
$env:REVIEWER_TEST_MODEL_RUN = $frozen
$env:REVIEWER_TEST_RELEASE = $source
& "$private\venv\Scripts\python.exe" -m unittest discover -s reviewer_app/tests -v
$env:REVIEWER_E2E_KEYS_FILE = "$private\access-keys.json"
$env:REVIEWER_E2E_URL = 'http://127.0.0.1:8765'
$env:REVIEWER_E2E_CAPTURE_DIR = "$private\screenshots"
Push-Location reviewer_app/web
npm.cmd run test:e2e
Pop-Location
```

The browser procedure expects a running app configured with the verified local source, the optional historical diagnostic, and pending cases. Run it against a separate evaluator workspace because it appends a real test-review event. It exercises unauthenticated denial, same-origin checks, validation, repeat import, ordered scores, masked case evidence, conflict handling, historical result views, reproducible export, role separation, mobile width and keyboard navigation. The independent evaluation itself remains an expert assessment.

The server is intended for a trusted local workstation. HTTPS terminators, shared identity providers, production secret vaults, database administration and independent security assessment are separate deployment requirements. No browser or application functionality reaches payment systems.

## Documentation

- Native model loading and exact feature order. [CatBoost load model](https://catboost.ai/docs/en/concepts/python-reference_catboost_load_model) · [CatBoost predictions](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_predict_proba) · [SHAP values](https://catboost.ai/docs/en/concepts/output-data_feature-analysis_shap-values)
- Local API and parameterized database access. [FastAPI security](https://fastapi.tiangolo.com/tutorial/security/first-steps/) · [Psycopg SQL parameters](https://www.psycopg.org/psycopg3/docs/basic/params.html) · [PostgreSQL constraints](https://www.postgresql.org/docs/17/ddl-constraints.html)
- Frontend code and pinned static build. [React reference](https://react.dev/reference/react) · [Vite production builds](https://vite.dev/guide/build.html)
