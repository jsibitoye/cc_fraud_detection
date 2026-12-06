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
