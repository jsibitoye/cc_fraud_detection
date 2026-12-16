# Credit card fraud detection under a review budget

**Which 209 transactions should investigators review first?** In a historical sample of 42,439 payments, the CatBoost ranking surfaced **42 of 52 fraud labels**. Logistic regression found 40. Reviewing the largest payments first found one.

**[Try the interactive benchmark](https://fraud-intelligence-lab.onrender.com/#compare)** · [Check the results](reports/independent_ulb_2026_12_05/evaluation.md#review-capacity-sensitivity) · [Read the study (PDF)](publication_package/revision_consolidated_2026_12_05/card-fraud-research-review-edition.pdf)

## What did 213 extra reviews find?

The dashboard uses recorded results. You can try it without installing software or uploading transaction data.

1. Select **ULB–Worldline** and keep the chart on **Found**.
2. Choose **0.50% per hour**. Expand **View comparison data** to see the counts.
3. Change the budget to **1.00% per hour**. Which rankings now tie?

| Hourly limit | Reviews | CatBoost | Logistic regression | Amount first |
| ---: | ---: | ---: | ---: | ---: |
| 0.10% | 39 | 28 | 25 | 0 |
| 0.50% | 209 | 42 | 40 | 1 |
| 1.00% | 422 | 42 | 42 | 2 |

**Logistic regression found two more fraud labels with the extra reviews. CatBoost stayed at 42.** Each method gets the same number of reviews, rounded down separately in each of six hourly windows. A tie in counts can still mean different transactions were selected.

<details>
<summary>Check the change locally with Node.js</summary>

From the repository root, run this with Node.js 24. It uses the dashboard’s own comparison function and aggregate counts. No packages, raw data or model files are required.

```sh
node --input-type=module -e "
import { datasets } from './dashboard/evidence.js'
import { compareTiers } from './dashboard/capacity.js'
for (const policy of ['catboost', 'logistic', 'amount']) {
  const steps = compareTiers('ulb', datasets.ulb, policy)
  const { extra, gain } = steps.find(s => s.start === '50' && s.end === '100')
  console.log(policy, extra, gain)
}"
```

Each line gives the ranking, extra reviews and additional fraud labels found.

```text
catboost 213 0
logistic 213 2
amount 213 1
```

See the [dashboard guide](dashboard/README.md) for the local build, offline version and evidence checks.

</details>

## Explore the research

- **Historical payments.** The [ULB–Worldline report](reports/independent_ulb_2026_12_05/evaluation.md) explains the chronological split and why six windows from the anonymized 2013 release support only descriptive conclusions.
- **Simulated payments.** The [Fraud Detection Handbook study](reports/handbook_2026_12_05/evaluation.md) compares daily review limits on independent synthetic data. Look for how the ranking changes across fraud scenarios.
- **Methods and evidence.** Start with the [independent evaluation guide](docs/research/independent-review.md), [reproduction instructions](docs/research/reproduction.md) or [manuscripts and revision history](publication_package/README_publication_package.md).

The dashboard replays aggregate counts and includes a separate [hypothetical workload calculator](https://fraud-intelligence-lab.onrender.com/#calculator). Running the frozen model in the [local reviewer workbench](reviewer_app/README.md) requires separately authorized model files and data. Neither benchmark establishes issuer effectiveness or financial savings. An [issuer comparison](docs/research/issuer-control-comparison.md) requires recorded control decisions on the same eligible population and mature outcomes.

<details>
<summary>Original synthetic training experiment</summary>

The earlier [training script](main.py) applies SMOTE to the training split and compares multiple models. Its input schema and evaluation differ from both dashboard benchmarks. For a local run in a prepared Python environment, supply one compatible synthetic CSV and a new version label. Replace the example path with your file.

```sh
python main.py --data path/to/synthetic.csv --version local01
```

The script writes the selected pipeline to `models_local01/` and the metrics and best-model report to `results_local01/`. Check the required columns in `load_data` before running.

</details>

Joshua Seyi Ibitoye reports starting this research in 2021. The preserved baseline dates to June 2026. The benchmark runs and release date to December 2026.

If you use the lab for teaching or model evaluation, **star this repository** to find it again. [Report a discrepancy](https://github.com/jsibitoye/cc_fraud_detection/issues/new) with the benchmark, budget and expected counts. Leave out transaction records and personal data.
