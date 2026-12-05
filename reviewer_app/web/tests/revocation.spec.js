import { test, expect, request } from '@playwright/test';
import { readFile } from 'node:fs/promises';

test.skip(process.env.REVIEWER_E2E_DISPOSABLE !== '1', 'Run this only against a disposable reviewer database');

test('operator revocation closes case, outcome and export access', async () => {
  const baseURL = process.env.REVIEWER_E2E_URL;
  const origin = new URL(baseURL).origin;
  const headers = { Origin: origin, 'X-Reviewer-Intent': 'local-review' };
  const keys = JSON.parse(await readFile(process.env.REVIEWER_E2E_KEYS_FILE, 'utf-8'));
  const operator = await request.newContext({ baseURL, extraHTTPHeaders: headers });
  const reviewer = await request.newContext({ baseURL, extraHTTPHeaders: headers });
  try {
    expect((await operator.post('/api/session', { data: { key: keys.operator } })).status()).toBe(200);
    expect((await reviewer.post('/api/session', { data: { key: keys.analyst } })).status()).toBe(200);
    const before = await reviewer.get('/api/queue?state=all');
    expect(before.status()).toBe(200);
    const initial = await before.json();
    const row = initial.cases[0].row_id;
    expect((await operator.delete('/api/authorization')).status()).toBe(200);
    for (const path of ['/api/queue', '/api/evidence', `/api/cases/${row}`, '/api/history']) {
      expect((await reviewer.get(path)).status()).toBe(404);
    }
    expect((await operator.post('/api/exports')).status()).toBe(404);
    expect((await operator.post('/api/import/local')).status()).toBe(404);
    const series = await (await operator.get('/api/audit')).json();
    expect(series.events[0].action).toBe('revoke');
  } finally { await operator.dispose(); await reviewer.dispose(); }
});
