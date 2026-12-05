import { datasets } from './evidence.js';

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat('en-US');
const decimal = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const percent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1, minimumFractionDigits: 1 });
const reports = 'https://github.com/jsibitoye/cc_fraud_detection/blob/main/reports';
const cohorts = {
  ulb: {
    name: 'ULB–Worldline',
    kind: 'Real anonymized payments',
    report: `${reports}/independent_ulb_2026_12_05/benchmark-result.json`,
    window: (periods) => `${periods} hourly review windows from the later-time 2013 cohort.`,
    scope: 'Each hour receives a fixed share of eligible payments, rounded down. The short evaluation window supports descriptive comparisons.',
    policies: [
      ['catboost', 'Frozen CatBoost', 'policy-lead'],
      ['logistic', 'Logistic regression', 'policy-model'],
      ['amount', 'Amount first', 'policy-reference'],
    ],
  },
  handbook: {
    name: 'Fraud Detection Handbook',
    kind: 'Independent synthetic simulation',
    report: `${reports}/handbook_2026_12_05/benchmark-result.json`,
    window: (periods) => `${periods} simulated days, ranked at the end of each day.`,
    scope: 'Every method receives the same slots each day. Uniform random is an analytical expectation. Results depend on the simulator’s fraud scenarios.',
    policies: [
      ['forest-e', 'Random Forest with history', 'policy-lead'],
      ['xgboost-e', 'XGBoost with history', 'policy-model'],
      ['catboost-e', 'CatBoost with history', 'policy-model'],
      ['amount_first', 'Amount first', 'policy-reference'],
      ['logistic-b', 'Logistic regression with amount and time', 'policy-model'],
      ['logistic-e', 'Logistic regression with history', 'policy-model'],
      ['random', 'Uniform random · expected', 'policy-reference'],
    ],
  },
};

const chartMetrics = {
  captures: {
    title: 'Fraud labels found',
    definition: 'Fraud-labeled transactions selected for review. Bars are relative to the largest displayed count.',
    value: (result) => result.captures,
    format: (value, expected) => (expected ? decimal : number).format(value),
  },
  recall: {
    title: 'Recall at the selected budget',
    definition: 'Share of the cohort’s fraud-labeled transactions selected for review.',
    value: (result) => result.recall,
    format: (value) => percent.format(value),
  },
  precision: {
    title: 'Precision at the selected budget',
    definition: 'Share of reviewed transactions that carry a fraud label.',
    value: (result) => result.precision,
    format: (value) => percent.format(value),
  },
};

const benchmark = byId('benchmark');
const budget = byId('budget');
const selectedBudgets = {};
let metricName = 'captures';

function displayComparison() {
  const cohort = cohorts[benchmark.value];
  const dataset = datasets[benchmark.value];
  const { reviews, matches } = dataset.budgets[budget.value];
  const metric = chartMetrics[metricName];
  const policies = cohort.policies.map(([key, name, style]) => ({
    name, style, expected: key === 'random', captures: matches[key],
    recall: matches[key] / dataset.fraud, precision: matches[key] / reviews,
  }));
  const largest = metricName === 'captures' ? Math.max(1, ...Object.values(matches)) : 1;

  byId('cohort-kind').textContent = cohort.kind;
  byId('cohort-window').textContent = cohort.window(dataset.periods);
  byId('cohort-scope').textContent = cohort.scope;
  byId('benchmark-source').href = cohort.report;
  byId('transaction-count').textContent = number.format(dataset.transactions);
  byId('fraud-count').textContent = number.format(dataset.fraud);
  byId('review-count').textContent = number.format(reviews);
  byId('chart-title').textContent = metric.title;
  byId('metric-note').textContent = metric.definition;
  byId('results-update').textContent = `${cohort.name}, ${number.format(reviews)} reviews per policy. ${metric.title}. ${policies.map((policy) => `${policy.name} ${metric.format(metric.value(policy), policy.expected)}`).join(', ')}.`;

  const chart = byId('results-chart');
  const rows = byId('results-table');
  chart.replaceChildren();
  rows.replaceChildren();
  for (const policy of policies) {
    const bar = document.createElement('li');
    bar.innerHTML = '<span class="policy-name"></span><span class="bar-track" aria-hidden="true"><i></i></span><strong></strong>';
    bar.classList.add(policy.style);
    bar.querySelector('.policy-name').textContent = policy.name;
    bar.querySelector('i').style.width = `${metric.value(policy) / largest * 100}%`;
    bar.querySelector('strong').textContent = metric.format(metric.value(policy), policy.expected);
    chart.append(bar);

    const row = rows.insertRow();
    const heading = document.createElement('th');
    heading.scope = 'row';
    heading.textContent = policy.name;
    row.append(heading);
    for (const value of [number.format(reviews), chartMetrics.captures.format(policy.captures, policy.expected), percent.format(policy.recall), percent.format(policy.precision)]) {
      row.insertCell().textContent = value;
    }
  }
}

function switchBenchmark() {
  const dataset = datasets[benchmark.value];
  budget.replaceChildren(...Object.entries(dataset.budgets).map(([id, value]) => new Option(value.label, id)));
  budget.value = selectedBudgets[benchmark.value] ?? dataset.defaultBudget;
  displayComparison();
}

benchmark.addEventListener('change', switchBenchmark);
budget.addEventListener('change', () => {
  selectedBudgets[benchmark.value] = budget.value;
  displayComparison();
});
const metricButtons = document.querySelectorAll('[data-metric]');
metricButtons.forEach((button) => {
  button.addEventListener('click', () => {
    metricName = button.dataset.metric;
    metricButtons.forEach((option) => option.setAttribute('aria-pressed', String(option === button)));
    displayComparison();
  });
});
switchBenchmark();

const calculator = byId('calculator-form');
const calculatorInputs = [...calculator.querySelectorAll('input')];
function updateCalculator() {
  const valid = calculatorInputs.every((input) => input.validity.valid);
  byId('calculator-error').hidden = valid;
  const population = byId('population').valueAsNumber;
  const prevalence = byId('prevalence').valueAsNumber;
  const assumedRecall = byId('recall').valueAsNumber;
  const available = Math.min(population, byId('slots').valueAsNumber);
  const fraud = Math.round(population * prevalence / 100);
  const found = Math.min(available, Math.round(fraud * assumedRecall / 100));
  const falseAlerts = Math.min(available - found, population - fraud);
  const observed = found + falseAlerts;
  byId('estimated-found').textContent = valid ? number.format(found) : '—';
  byId('estimated-missed').textContent = valid ? number.format(fraud - found) : '—';
  byId('estimated-false-alerts').textContent = valid ? number.format(falseAlerts) : '—';
  byId('estimated-precision').textContent = valid && observed ? percent.format(found / observed) : '—';

  const foundShare = valid && fraud > 0 ? found / fraud * 100 : 0;
  const missedShare = valid && fraud > 0 ? 100 - foundShare : 0;
  const description = valid
    ? `${number.format(found)} frauds found and ${number.format(fraud - found)} frauds missed out of ${number.format(fraud)} estimated frauds`
    : 'Fraud outcomes will appear when all inputs are valid';
  byId('scenario-found').style.width = `${foundShare}%`;
  byId('scenario-missed').style.width = `${missedShare}%`;
  byId('scenario-visual').setAttribute('aria-label', description);
}
calculator.addEventListener('input', updateCalculator);
calculator.addEventListener('reset', () => requestAnimationFrame(updateCalculator));
calculator.addEventListener('submit', (event) => event.preventDefault());
updateCalculator();

const colorScheme = matchMedia('(prefers-color-scheme: light)');
const switchTheme = byId('theme-switch');
const themeKey = 'fraud-lab-color-theme';
let theme;
try { theme = localStorage.getItem(themeKey); } catch { /* Use the system theme if storage is unavailable. */ }

function drawCapacityCurve() {
  const canvas = byId('capacity-curve');
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.ceil(width * scale);
  canvas.height = Math.ceil(height * scale);
  const context = canvas.getContext('2d');
  context.scale(scale, scale);
  const colors = getComputedStyle(canvas);
  const budgets = Object.values(datasets.ulb.budgets).sort((left, right) => left.reviews - right.reviews);
  const min = budgets[0].reviews;
  const max = budgets.at(-1).reviews;
  const xStart = 30;
  const xEnd = width - 27;
  const yBase = height - 27;
  const x = (reviews) => xStart + (reviews - min) / (max - min) * (xEnd - xStart);
  const y = (fraud) => yBase - fraud / 50 * (yBase - 10);

  context.font = '11px ui-monospace, Consolas, monospace';
  context.fillStyle = colors.getPropertyValue('--muted');
  context.strokeStyle = colors.getPropertyValue('--line');
  context.textAlign = 'right';
  context.textBaseline = 'middle';
  for (let label = 0; label <= 50; label += 10) {
    context.beginPath();
    context.moveTo(xStart, y(label));
    context.lineTo(xEnd, y(label));
    context.stroke();
    context.fillText(String(label), xStart - 8, y(label));
  }
  context.textAlign = 'center';
  budgets.forEach(({ reviews }) => context.fillText(number.format(reviews), x(reviews), height - 10));

  for (const [policy, , style] of [...cohorts.ulb.policies].reverse()) {
    const color = colors.getPropertyValue(`--${style}`);
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = 2;
    context.beginPath();
    budgets.forEach(({ reviews, matches }, index) => {
      if (index === 0) context.moveTo(x(reviews), y(matches[policy]));
      else context.lineTo(x(reviews), y(matches[policy]));
    });
    context.stroke();
    budgets.forEach(({ reviews, matches }) => {
      context.beginPath();
      context.arc(x(reviews), y(matches[policy]), 3, 0, 2 * Math.PI);
      context.fill();
    });
  }
}

function applyTheme() {
  const applied = theme === 'light' || theme === 'dark' ? theme : colorScheme.matches ? 'light' : 'dark';
  document.documentElement.dataset.theme = applied;
  document.querySelector('meta[name="theme-color"]').content = getComputedStyle(document.documentElement).getPropertyValue('--page').trim();
  switchTheme.setAttribute('aria-pressed', String(applied === 'light'));
  switchTheme.title = applied === 'light' ? 'Switch to dark theme' : 'Switch to light theme';
  drawCapacityCurve();
}

switchTheme.addEventListener('click', () => {
  theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  try { localStorage.setItem(themeKey, theme); } catch { /* The current page keeps the selected theme. */ }
  applyTheme();
});
colorScheme.addEventListener('change', applyTheme);
applyTheme();
new ResizeObserver(drawCapacityCurve).observe(byId('capacity-curve'));
