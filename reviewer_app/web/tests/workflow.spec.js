import { test, expect, request } from '@playwright/test';
import { mkdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';

const keyPath = process.env.REVIEWER_E2E_KEYS_FILE;
const screenshotPath = process.env.REVIEWER_E2E_CAPTURE_DIR;
const baseURL = process.env.REVIEWER_E2E_URL || 'http://127.0.0.1:8765';
const origin = new URL(baseURL).origin;
const headers = { Origin: origin, 'X-Reviewer-Intent': 'local-review' };

test.skip(!keyPath, 'Provide private test keys for the loopback reviewer workspace');
test.describe.configure({ mode: 'serial' });

async function keys() { return JSON.parse(await readFile(keyPath, 'utf-8')); }
async function snapshot(page, name, locator, masks = []) {
  if (screenshotPath) {
    await mkdir(screenshotPath, { recursive: true });
    const options = { path: join(screenshotPath, name), animations: 'disabled', mask: masks, maskColor: '#e3ebf7' };
    if (locator) await locator.screenshot(options);
    else await page.screenshot({ ...options, fullPage: true });
  }
}
async function login(page, key) {
  await page.goto('/');
  await page.getByLabel('Access key').fill(key);
  await page.getByRole('button', { name: 'Sign in', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Fraud investigation workspace' })).toBeVisible();
}

test('validates scope, scores the public release, records review and exports aggregate evidence', async ({ page }) => {
  const credentials = await keys();
  const unsigned = await request.newContext({ baseURL });
  expect((await unsigned.get('/api/queue')).status()).toBe(401);
  expect((await unsigned.post('/api/session', { data: { key: credentials.operator } })).status()).toBe(403);
  await unsigned.dispose();

  await page.setViewportSize({ width: 1440, height: 960 });
  await login(page, credentials.operator);
  const original = await (await page.request.get('/api/home')).json();
  if (original.dataset.status === 'authorized') {
    await page.getByRole('button', { name: 'Datasets', exact: true }).click();
    await page.getByRole('button', { name: 'Import verified local release' }).click();
    await expect(page.getByText('Verified release scored and imported.')).toBeVisible({ timeout: 60000 });
  }
  const invalid = await page.request.post('/api/import/upload', { headers: { ...headers, 'Content-Type': 'text/csv' }, data: 'broken' });
  expect(invalid.status()).toBe(413);
  const duplicate = await page.request.post('/api/import/local', { headers });
  expect(duplicate.status()).toBe(409);
  await page.getByRole('button', { name: 'Overview', exact: true }).click();
  await expect(page.getByText('Imported and verified')).toBeVisible();
  await expect(page.getByText('42,439', { exact: true })).toBeVisible();
  await snapshot(page, 'overview.png');
  await page.getByRole('button', { name: 'Review queue', exact: true }).click();
  await expect(page.getByRole('button', { name: /Inspect source row/ }).first()).toBeVisible();
  const queue = await (await page.request.get('/api/queue?state=all&limit=25')).json();
  expect(queue.matched).toBe(209);
  expect(queue.cases.map(c => c.window_rank)).toEqual(Array.from({ length: 25 }, (_, i) => i + 1));
  expect(queue.cases.every(c => !Object.hasOwn(c, 'observed_label'))).toBe(true);
  const dbQueue = await (await page.request.get('/api/queue?state=pending&limit=25')).json();
  const caseId = dbQueue.cases[0].row_id;
  const caseJson = await (await page.request.get(`/api/cases/${caseId}`)).json();
  expect(caseJson.case.observed_label).toBeNull();
  expect(caseJson.case.explanation.largest_contributions).toHaveLength(5);
  await page.getByRole('button', { name: `Inspect source row ${caseId}` }).click();
  await expect(page.getByRole('heading', { name: 'Largest contributions to the model margin' })).toBeVisible();
  await snapshot(page, 'investigation.png', page.locator('.case-panel'));
  await snapshot(page, 'investigation-redacted.png', page.locator('.case-panel'), [
    page.locator('.case-panel h2'), page.locator('.case-metrics strong'),
    page.locator('.case-panel > p').first(), page.locator('.case-panel tbody'),
  ]);
  await page.getByRole('combobox', { name: 'Disposition', exact: true }).selectOption('inconclusive');
  await page.getByRole('combobox', { name: 'Reason', exact: true }).selectOption('insufficient_context');
  await page.getByRole('button', { name: 'Save decision' }).click();
  await expect(page.getByText('Review saved.')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Decision history' })).toBeVisible();
  const stale = await page.request.post(`/api/cases/${caseId}/reviews`, { headers, data: { revision: 0, verdict: 'dismiss', reason: 'low_signal' } });
  expect(stale.status()).toBe(409);

  await page.getByRole('button', { name: 'Review history', exact: true }).click();
  const savedRow = page.getByRole('row').filter({ has: page.getByRole('cell', { name: String(caseId), exact: true }) });
  await expect(savedRow.getByText('Insufficient transaction context')).toBeVisible();
  await page.getByRole('button', { name: 'Research results', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Threshold analysis' })).toBeVisible();
  await expect(page.getByText('Historical v5 Random Forest · Synthetic development sources')).toBeVisible();
  await page.getByRole('button', { name: '10 per 1,000', exact: true }).click();
  await expect(page.getByRole('cell', { name: '422', exact: true }).first()).toBeVisible();
  await snapshot(page, 'research-results.png');

  await page.getByRole('button', { name: 'Exports', exact: true }).click();
  const downloaded = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download assessment JSON' }).click();
  const item = await downloaded;
  const result = JSON.parse(await readFile(await item.path(), 'utf8'));
  expect(result.content_sha256).toMatch(/^[a-f0-9]{64}$/);
  expect(result.assessment.research_evidence.performance.cohort.eligible_rows).toBe(42439);
  expect(result.assessment.human_review_summary.decision_events).toBeGreaterThanOrEqual(1);
  expect(JSON.stringify(result)).not.toMatch(/"row_id"|"features"|"features_sha256"|verification-keys/);
  const alternate = await (await page.request.post('/api/exports', { headers })).json();
  expect(alternate.content_sha256).toBe(result.content_sha256);
  await page.getByRole('button', { name: 'Sign out' }).click();
  expect((await page.request.get('/api/queue')).status()).toBe(401);
  await login(page, credentials.analyst);
  expect((await page.request.post('/api/exports', { headers })).status()).toBe(403);
  expect((await page.request.delete('/api/authorization', { headers })).status()).toBe(403);
  await page.setViewportSize({ width: 430, height: 932 });
  await expect(page.getByRole('heading', { name: 'Fraud investigation workspace' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(430);
  await snapshot(page, 'overview-mobile.png');
  // Check the first keyboard stop surfaces the skip navigation link.
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Fraud investigation workspace' })).toBeVisible();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused();
});
