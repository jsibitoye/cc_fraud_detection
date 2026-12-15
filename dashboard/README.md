# Fraud Intelligence Research Lab

The public dashboard displays recorded benchmark results and a separate hypothetical workload calculator. The original ULB–Worldline benchmark uses anonymized payments. The Fraud Detection Handbook cohort uses independent simulated data. Both compare methods using equal investigator capacity on each cohort.

The [independent evaluation guide](../docs/research/independent-review.md) links the corrected manuscript, benchmark methods and authorized local workbench. The dashboard references the corrected manuscript and guide at its release commit; the benchmark artifacts remain pinned to the original evidence revision.

## Run locally

From this directory, use Node.js and npm to validate the compact evidence and build the static assets. Run the server command with Python 3, then open http://127.0.0.1:8070.

```sh
npm run evidence:check
npm run build
python -m http.server 8070 --bind 127.0.0.1 --directory dist
```

The extraction script reads tracked aggregate results, verifies equivalent review counts, and regenerates the compact `evidence.js` with `npm run evidence:sync`. The [public evidence manifest](evidence-manifest.json) identifies the source revision and exact Git blob SHA-256 digests for the study materials. The [research reproduction guide](../docs/research/reproduction.md) describes full analysis. The [local workbench guide](../reviewer_app/README.md) describes authorized inference, investigator review and evidence export.

## Render

| Setting | Value |
| --- | --- |
| Service type | Static Site |
| Branch | `main` |
| Root directory | `dashboard` |
| Build command | `npm run build` |
| Publish directory | `dist` |

Render serves only the generated static files. The build records the exact deployed commit in the page footer. The Git source is public and uses manual deployment. After updating the public branch, run a manual deploy and confirm that the Deploys page shows the intended revision as live. The first deployment can be replaced by a corrected release. Once a prior successful release exists, use Render's rollback to restore it and verify the revision and public page. [Render deployment documentation](https://render.com/docs/deploys) · [Render rollback documentation](https://render.com/docs/rollbacks)

The local workbench operates separately with authorized model and data files. Actual issuer evaluation requires recorded control decisions, the matching eligible population, and mature outcomes.

## What extra reviews found

Choose a cohort in Benchmarks and a ranking method under **What did extra reviews find?** The upper chart compares methods at the selected budget. The lower panel compares every adjacent pair of compatible budgets for one method. It retains your method choice separately for each cohort. Each window uses one fixed ranking so a larger quota adds reviews to the smaller queue. Yield equals the additional positive labels divided by additional reviews.

The daily percentage rule can change its position relative to fixed quotas on different days. The simulation's lower panel therefore compares only 25, 50, 100 and 200 daily slots. Random ranking is an expectation and stays in the upper chart. These descriptive changes do not predict prevention or future performance. The hypothetical simulator rounds decimal half-counts up before applying capacity constraints.

After building, open `dist/fraud-lab-offline.html` directly in a browser or download it from the built site's Evidence section. It embeds the two aggregate series and static application, including the simulator. External study links require connectivity. Rebuild from a clean release checkout for a traceable copy.

## Integrity and checks

Run `npm test` from this directory for the dependency-free tests. `npm run evidence:check` checks the two report fingerprints against the manifest after normalizing checkout line endings and reproduces the compact module. Standalone builds also verify the LF-normalized SHA-256 of that module before loading or writing it. For a deliberate evidence revision, review source blobs, manifest, extraction, fingerprints and pinned links together. The pinned data is a consistency check within trusted source code. Keep the historical reports unchanged when updating the UI.

The [dashboard workflow](../.github/workflows/dashboard.yml) uses the locked Playwright dependency in the reviewer frontend and the hosted runner's Chrome. After `npm ci --ignore-scripts --no-audit --no-fund` in `reviewer_app/web`, run `npm run build` and `npm run test:browser` here with Chrome installed. Checks exercise the built site at three widths and open the actual standalone file. See the [decision and validation record](../docs/continuous-improvement/2026-12-15-review-capacity.md).
