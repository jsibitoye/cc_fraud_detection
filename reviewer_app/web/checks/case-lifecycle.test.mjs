import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import test from 'node:test';
import { JSDOM, VirtualConsole } from 'jsdom';

// Run the production bundle with an in-memory API. No listener, credentials,
// model artifacts, source dataset, or database is involved in these UI checks.
const assets = new URL('../dist/assets/', import.meta.url);
const scripts = (await readdir(assets)).filter(name => name.endsWith('.js'));
assert.equal(scripts.length, 1, 'Expected one application bundle; review the harness if code splitting changes');
const bundle = await readFile(new URL(scripts[0], assets), 'utf8');

function deferred() {
  let resolve;
  const promise = new Promise(accept => { resolve = accept; });
  return { promise, resolve };
}

function response(body, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: async () => structuredClone(body) };
}

async function settled() {
  // Flush the fetch promise chain, then React's queued render in another turn.
  await delay(0);
  await delay(0);
}

async function until(check, description) {
  const deadline = performance.now() + 2000;
  while (!check()) {
    if (performance.now() >= deadline) assert.fail(`Timed out: ${description}`);
    await delay(1);
  }
}

async function workspace(t) {
  const failures = [];
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('jsdomError', error => failures.push(error));
  virtualConsole.on('error', error => failures.push(error));
  const dom = new JSDOM('<!doctype html><div id="root"></div>', {
    url: 'http://127.0.0.1:8765/', runScripts: 'outside-only', pretendToBeVisual: true, virtualConsole,
  });
  const { window } = dom;
  const document = window.document;
  const calls = [];
  const held = [];
  const history = new Map([[101, []], [202, []]]);
  const metrics = {
    cohort: { eligible_rows: 2, observed_blocks: 1, fraud_cases: 1 },
    capacities: [{ available_slots: 2, policies: {
      catboost: { true_positives: 1, precision: 0.5 },
      logistic: { true_positives: 1, precision: 0.5 },
      amount: { true_positives: 0, precision: 0 },
    } }],
  };
  function row(id) {
    return {
      row_id: id, elapsed: id, amount: 10, score: 0.5, review_window: 1,
      window_rank: id === 101 ? 1 : 2, capacity: 2, cutoff: 0.5,
      input_sha256: '1'.repeat(64), observed_label: history.get(id).length ? 0 : null,
      explanation: { largest_contributions: [{ feature: 'V1', input: 0, margin_shift: 0.2 }] },
    };
  }
  function reply(url, options) {
    const path = new URL(url, window.location.href).pathname;
    if (path === '/api/home') return response({
      role: 'operator', dataset: { status: 'ready' }, catalog: { benchmarks: [{ metrics }] },
      registry: {}, has_local_source: false,
    });
    if (path === '/api/evidence') return response({ performance: metrics });
    if (path === '/api/queue') return response({
      cases: [row(101), row(202)], matched: 2,
      windows: [{ review_window: 1, capacity: 2, selected: 2 }],
    });
    const match = path.match(/^\/api\/cases\/(101|202)(\/reviews)?$/);
    if (match) {
      const id = Number(match[1]);
      if (match[2]) {
        assert.equal(options.method, 'POST');
        const decision = JSON.parse(options.body);
        assert.equal(decision.revision, history.get(id).length, 'Submit the displayed revision');
        history.get(id).push({ ...decision, revision: decision.revision + 1,
          reviewer: 'operator', recorded_at: '2026-12-15T20:00:00Z' });
        return response({ revision: decision.revision + 1 });
      }
      return response({ case: row(id), history: history.get(id), registry: {
        policy_id: 'synthetic-ui-fixture', model_sha256: '2'.repeat(64), preprocessing_sha256: '3'.repeat(64),
      } });
    }
    throw new Error(`Unexpected synthetic API request: ${options.method} ${url}`);
  }
  window.fetch = async (url, options = {}) => {
    calls.push({ url, ...options });
    const index = held.findIndex(item => item.url === url && item.method === options.method);
    if (index >= 0) {
      const [item] = held.splice(index, 1);
      item.started.resolve();
      const failure = await item.finished.promise;
      return failure ? response({ detail: failure.detail }, failure.status) : reply(url, options);
    }
    try { return reply(url, options); }
    catch (error) { failures.push(error); throw error; }
  };
  t.after(() => {
    window.close();
    assert.deepEqual(failures, [], 'No runtime errors or unexpected API calls');
  });
  function button(name) {
    const element = [...document.querySelectorAll('button')]
      .find(node => node.getAttribute('aria-label') === name || node.textContent === name);
    assert.ok(element, `Missing button: ${name}`);
    return element;
  }
  function hold(method, url) {
    const item = { method, url, started: deferred(), finished: deferred() };
    held.push(item);
    return { started: item.started.promise,
      release: async failure => { item.finished.resolve(failure); await settled(); } };
  }
  function save() {
    document.querySelector('[name="verdict"]').value = 'inconclusive';
    document.querySelector('[name="reason"]').value = 'insufficient_context';
    document.querySelector('form.decision').dispatchEvent(new window.Event('submit', { bubbles: true, cancelable: true }));
  }
  function heading() { return document.querySelector('#case-title')?.textContent ?? null; }
  async function open(id) {
    button(`Inspect source row ${id}`).click();
    await until(() => heading() === `Source row ${id}`, `case ${id} opens`);
  }
  window.eval(bundle);
  await until(() => document.querySelector('.hero'), 'initial workspace');
  button('Review queue').click();
  await until(() => document.querySelector('[aria-label="Inspect source row 101"]'), 'synthetic queue');
  return { document, calls, history, button, hold, save, open, heading };
}

test('closing a case discards an already pending case response', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  const pending = ui.hold('GET', '/api/cases/202');
  ui.button('Inspect source row 202').click();
  await pending.started;
  ui.button('Close case').click();
  await settled();
  assert.equal(ui.heading(), null);
  await pending.release();
  assert.equal(ui.heading(), null, 'A closed case panel must stay closed after an older request completes');
});

test('a completed save does not replace a subsequently opened case', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  const pending = ui.hold('POST', '/api/cases/101/reviews');
  ui.save();
  await pending.started;
  await ui.open(202);
  assert.equal(ui.document.querySelector('.case-panel button.primary').disabled, false,
    'The new case has its own save state');
  await pending.release();
  assert.equal(ui.history.get(101).length, 1, 'The submitted review still commits');
  assert.equal(ui.heading(), 'Source row 202', 'Saving an older case must preserve the newer selection');
  assert.equal(ui.document.querySelector('form.decision [role="status"]').textContent, '');
});

test('a save completion cannot supersede a newer case request still in flight', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  const saving = ui.hold('POST', '/api/cases/101/reviews');
  ui.save();
  await saving.started;
  const opening = ui.hold('GET', '/api/cases/202');
  ui.button('Inspect source row 202').click();
  await opening.started;
  await saving.release();
  await opening.release();
  assert.equal(ui.heading(), 'Source row 202', 'Finishing A must not supersede the already requested B');
  assert.equal(ui.calls.filter(call => call.url === '/api/cases/101').length, 1,
    'Do not start an obsolete refresh for A');
});

test('closing a case while saving does not reopen it after the save', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  const pending = ui.hold('POST', '/api/cases/101/reviews');
  ui.save();
  await pending.started;
  ui.button('Close case').click();
  await settled();
  await pending.release();
  assert.equal(ui.history.get(101).length, 1);
  assert.equal(ui.heading(), null, 'Finishing an already submitted review must not reopen its closed case');
  await until(() => ui.calls.filter(call => call.url.startsWith('/api/queue?')).length === 2,
    'committed review refreshes the queue');
  assert.equal(ui.calls.filter(call => call.url.startsWith('/api/queue?')).length, 2,
    'A committed review still refreshes the queue');
  assert.equal(ui.calls.filter(call => call.url === '/api/home').length, 2,
    'A committed review still refreshes workspace counts');
});

test('closing and reopening the same row isolates the new case session', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  const saving = ui.hold('POST', '/api/cases/101/reviews');
  ui.save();
  await saving.started;
  ui.button('Close case').click();
  await settled();
  await ui.open(101);
  assert.equal(ui.document.querySelector('form.decision [role="status"]').textContent, '');
  await saving.release();
  assert.equal(ui.heading(), 'Source row 101');
  assert.equal(ui.calls.filter(call => call.url === '/api/cases/101').length, 2,
    'An earlier session must not refresh the reopened case even when the row matches');
  assert.equal(ui.document.querySelector('form.decision [role="status"]').textContent, '');
});

test('saving and amending the current case refreshes its revision', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  ui.save();
  await until(() => ui.document.querySelector('form.decision [role="status"]')?.textContent === 'Review saved.', 'save receipt');
  assert.equal(ui.history.get(101).length, 1);
  assert.match(ui.document.querySelector('.case-panel').textContent, /Decision history/);
  ui.save();
  await until(() => ui.history.get(101).length === 2, 'amended review');
  await until(() => ui.document.querySelector('form.decision [role="status"]')?.textContent === 'Review saved.', 'amend receipt');
  assert.equal(ui.heading(), 'Source row 101');
});

test('a newly opened case does not inherit another case save receipt', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  ui.save();
  await until(() => ui.document.querySelector('form.decision [role="status"]')?.textContent === 'Review saved.', 'save receipt');
  await ui.open(202);
  assert.equal(ui.document.querySelector('form.decision [role="status"]').textContent, '',
    'An unreviewed case must not display a previous case save receipt');
  assert.equal(ui.document.querySelector('[name="verdict"]').value, '');
});

test('out-of-order case reads retain the most recent selection', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  const pending = ui.hold('GET', '/api/cases/101');
  ui.button('Inspect source row 101').click();
  await pending.started;
  await ui.open(202);
  await pending.release();
  assert.equal(ui.heading(), 'Source row 202');
});

test('a late failed save is not shown as an error on another case', { timeout: 5000 }, async t => {
  const ui = await workspace(t);
  await ui.open(101);
  const pending = ui.hold('POST', '/api/cases/101/reviews');
  ui.save();
  await pending.started;
  await ui.open(202);
  await pending.release({ status: 409, detail: 'Synthetic stale review conflict for case 101' });
  assert.equal(ui.heading(), 'Source row 202');
  assert.equal(ui.document.querySelector('.case-panel [role="alert"]') === null, true,
    'A conflict from an older case belongs to that case, not the current one');
  assert.equal(ui.document.querySelector('button.primary').disabled, false);
});
