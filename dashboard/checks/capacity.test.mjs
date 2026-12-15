import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compareTiers, roundPercent } from '../capacity.js';
import { datasets } from '../evidence.js';

test('marginal returns are measured per method and include a real plateau', () => {
  const steps = key => compareTiers('ulb', datasets.ulb, key);
  assert.deepEqual(steps('catboost'), [
    {start:'10', end:'50', extra:170, gain:14, other:156, yield:14 / 170},
    {start:'50', end:'100', extra:213, gain:0, other:213, yield:0},
  ]);
  assert.deepEqual(steps('logistic').map(row => row.gain), [15, 2]);
  assert.deepEqual(steps('amount').map(row => row.gain), [1, 1]);
});

test('only fixed daily quotas and observed policies are included for the simulation', () => {
  const steps = key => compareTiers('handbook', datasets.handbook, key);
  assert.deepEqual(steps('forest-e').map(row => [row.extra, row.gain]),
    [[1075, 149], [2150, 70], [4300, 65]]);
  assert.deepEqual(steps('xgboost-e').map(row => row.gain), [164, 112, 84]);
  assert.throws(() => steps('random'));
  assert.throws(() => steps('unavailable'));
  assert.throws(() => compareTiers('unknown', datasets.ulb, 'catboost'));
});

test('all 24 transitions conserve counts and reconcile with the cumulative reports', () => {
  let count = 0;
  for (const [name, data] of Object.entries(datasets)) {
    const first = data.budgets[name === 'ulb' ? '10' : '25'];
    const last = data.budgets[name === 'ulb' ? '100' : '200'];
    for (const key of Object.keys(first.matches).filter(key => key !== 'random')) {
      const rows = compareTiers(name, data, key);
      count += rows.length;
      for (const row of rows) {
        assert.equal(row.other + row.gain, row.extra);
        assert.equal(row.yield, row.gain / row.extra);
        assert.ok(row.yield >= 0 && row.yield <= 1);
      }
      assert.equal(rows.reduce((n, row) => n + row.gain, first.matches[key]), last.matches[key]);
      assert.equal(rows.reduce((n, row) => n + row.extra, first.reviews), last.reviews);
    }
  }
  assert.equal(count, 24);
});

test('malformed totals, missing tiers, decreasing queues and impossible gains are rejected', () => {
  for (const alter of [
    d => delete d.fraud, d => d.fraud = 52.5, d => d.transactions = NaN,
    d => d.periods = 0, d => d.transactions = 20, d => delete d.budgets[50],
    d => d.budgets[50].reviews = 39, d => d.budgets[50].reviews = 43,
    d => d.budgets[50].matches.catboost = 22, d => d.budgets[50].matches.catboost = 35.5,
    d => d.budgets[50].matches.catboost = 53, d => delete d.budgets[100].matches.catboost,
  ]) {
    const d = structuredClone(datasets.ulb);
    alter(d);
    assert.throws(() => compareTiers('ulb', d, 'catboost'));
  }
});

test('scenario rounds decimal half-counts up without moving nearby counts across a tie', () => {
  assert.equal(roundPercent(375, 9.2), 35);
  assert.equal(roundPercent(5000, 0.57), 29);
  assert.equal(roundPercent(375, 9.199999999999), 34);
  assert.equal(roundPercent(1e9, 5e-8), 1);
  assert.equal(roundPercent(1e9, 4.999e-8), 0);
  assert.equal(roundPercent(1e9, 100), 1e9);
  assert.equal(roundPercent(0, 100), 0);
  assert.throws(() => roundPercent(1, Infinity));
  for (const size of [1, 375, 5000, 123456, 1e9]) {
    for (let bp = 0; bp <= 10000; bp++) {
      assert.equal(roundPercent(size, bp / 100), Math.floor((size * bp + 5000) / 10000));
    }
  }
});
