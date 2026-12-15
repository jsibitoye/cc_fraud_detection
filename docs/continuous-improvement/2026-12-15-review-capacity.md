# Review capacity, evidence consistency and offline access

Prepared December 15, 2026. Initial comparison used commit `5024f71ae5f01efa258f87eb3ed613b56696e813`. Integration base `611159d321b13ece8167cf40b7338aab94ac6a0e` preserved the dashboard and both aggregate reports unchanged. This change uses recorded aggregates only. There were no new training runs, thresholds, model selections or edits to historical research materials.

## Decisions supported

The original chart compared ranking methods at one budget. The new panel compares adjacent quotas for the same method. Both [hourly](../../research_pipeline/benchmark_metrics.py) and [daily](../../research_pipeline/handbook_metrics.py) evaluations rank once per method and window, with stable tie resolution. Larger fixed quotas or increasing hourly fractions select nested prefixes within each window. Subtraction thus describes the extra reviewed transactions. Aggregate checks alone cannot reconstruct individual queue membership.

| Historical method | Review totals | Added reviews | Added fraud labels | Other added reviews | Yield |
| --- | --- | ---: | ---: | ---: | ---: |
| Frozen CatBoost | 39 → 209 | 170 | 14 | 156 | 8.2% |
| Frozen CatBoost | 209 → 422 | 213 | 0 | 213 | 0.0% |
| Logistic regression | 209 → 422 | 213 | 2 | 211 | 0.9% |
| Amount first | 209 → 422 | 213 | 1 | 212 | 0.5% |

The plateau describes six hourly windows containing 52 fraud labels. Ten were still missed at 422 CatBoost reviews. None of these differences establish the best staffing level, savings, future impact or a limit on detectable fraud. For the 43-day simulation we exclude the variable daily fraction and the analytical random expectation from this panel. The existing equal-budget comparison still includes them.

## Reproductions and tests

In an isolated copy, changing only the first CatBoost count of 42 to 43 in `dashboard/evidence.js` passed the original standalone build and shipped the incorrect value. The new build exited 1 before creating the asset. The [tests](../../dashboard/checks/evidence.test.mjs) preserve the exercise, a check before module evaluation, a CRLF control and an edit to an undisplayed report field. The pinned module fingerprint protects against drift under trusted build code. This does not independently authenticate a coordinated rewrite of code and data.

Binary multiplication rounded 375 × 9.2% to 34 and 5,000 × 0.57% to 28 in the hypothetical simulator. The corrected function computes half-up rounding from the normalized finite input's decimal representation and returns 35 and 29. Both prevalence and assumed recall use it. The input still has the browser's numeric precision.

From `dashboard/` on Node 24.24.0 the following local checks passed.

```sh
npm run evidence:check
npm test
npm run build
node --check app.js
node --check checks/browser.mjs
```

Eight tests passed, including all 24 compatible tier changes across nine observed policies, malformed data checks and 50,005 integer-reference percentage cases. A separate AI technical review reconciled the tier changes with both report blobs and checked another grid of 700,007 percentage inputs. The portable file's embedded styles, icon, application and two source modules decoded to the same built assets. AI review does not establish external adoption or human validation.

The [hosted workflow](../../.github/workflows/dashboard.yml) validates the exact integrated revision in Chrome. Inspect the release commit's actual check status separately before relying on browser results. No public deployment is asserted here. The live site uses a separate manual release and its footer identifies the serving revision.
