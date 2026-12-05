import { readFile, writeFile } from 'node:fs/promises';

const repo = new URL('../../', import.meta.url);
const readJson = async (path) => JSON.parse(await readFile(new URL(path, repo), 'utf8'));
const { metrics: ulb, primary_budget_bps: primaryBudget } = await readJson('reports/independent_ulb_2026_12_05/benchmark-result.json');
const handbook = await readJson('reports/handbook_2026_12_05/benchmark-result.json');
const [firstDay, lastDay] = handbook.final_days;

const handbookPolicies = ['forest-e', 'xgboost-e', 'catboost-e', 'amount_first', 'logistic-b', 'logistic-e'];
const handbookBudgets = {
  25: '25 per day',
  50: '50 per day',
  100: '100 per day',
  200: '200 per day',
  '0_5_percent': '0.50% per day',
};

const availableBudgets = ulb.capacities.map(({ budget_bps, available_slots, policies }) => {
  if (!Object.values(policies).every(({ alerts }) => alerts === available_slots)) {
    throw new Error(`ULB policies use different capacity at ${budget_bps} basis points`);
  }
  return [budget_bps, {
    label: `${(budget_bps / 100).toFixed(2)}% per hour`,
    reviews: available_slots,
    matches: Object.fromEntries(Object.entries(policies).map(([key, result]) => [key, result.true_positives])),
  }];
});

const dailyBudgets = Object.entries(handbookBudgets).map(([key, label]) => {
  const random = key === '0_5_percent' ? handbook.random_daily_0_5_percent : handbook.random_daily_capacity[key];
  const matches = Object.fromEntries(handbookPolicies.map((policy) => {
    const { alerts, tp } = handbook.arms[policy].daily_capacity[key];
    if (alerts !== random.alerts) {
      throw new Error(`Handbook policy ${policy} uses different capacity at ${key}`);
    }
    return [policy, tp];
  }));
  return [key, { label, reviews: random.alerts, matches: { ...matches, random: random.expected_tp } }];
});

const data = {
  ulb: {
    transactions: ulb.cohort.eligible_rows,
    fraud: ulb.cohort.fraud_cases,
    periods: ulb.cohort.observed_blocks,
    defaultBudget: String(primaryBudget),
    budgets: Object.fromEntries(availableBudgets),
  },
  handbook: {
    transactions: handbook.final_rows,
    fraud: handbook.final_fraud_labels,
    periods: lastDay - firstDay + 1,
    defaultBudget: '50',
    budgets: Object.fromEntries(dailyBudgets),
  },
};

const output = new URL('../evidence.js', import.meta.url);
const generated = `// Generated from the tracked aggregate reports with npm run evidence:sync.\nexport const datasets = ${JSON.stringify(data, null, 2)};\n`;
if (process.argv.includes('--check')) {
  const checkedIn = (await readFile(output, 'utf8')).replace(/\r\n/g, '\n');
  if (checkedIn !== generated) {
    throw new Error('Dashboard evidence differs from the source reports. Run npm run evidence:sync.');
  }
  console.log('Dashboard data matches both aggregate benchmark reports');
} else {
  await writeFile(output, generated);
}
