// Hosted UI regression. Serve only allowlisted build output from memory.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';

const {chromium} = createRequire(new URL('../../reviewer_app/web/package.json', import.meta.url))('@playwright/test');
const origin = 'https://lab.invalid';
const types = {'index.html':'text/html', 'app.js':'text/javascript', 'capacity.js':'text/javascript',
  'evidence.js':'text/javascript', 'styles.css':'text/css', 'favicon.png':'image/png'};
const browser = await chromium.launch({channel:'chrome'});
console.log('Chrome', browser.version());
try {
  const offline = new URL('../dist/fraud-lab-offline.html', import.meta.url).href;
  for (const [width, portable] of [[1440,false], [390,false], [320,false], [390,true]]) {
    const page = await browser.newPage({viewport:{width,height:900}, reducedMotion:'reduce'});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.setDefaultTimeout(7000);
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (portable && url.href === offline) return route.continue();
      const file = url.pathname.slice(1) || 'index.html';
      if (portable || url.origin !== origin || !Object.hasOwn(types, file)) {
        errors.push('Unexpected request to ' + url.origin);
        return route.abort();
      }
      return route.fulfill({contentType:types[file], body:await readFile(new URL('../dist/' + file, import.meta.url))});
    });
    await page.goto(portable ? offline : origin + '/');
    const $ = selector => page.locator(selector);
    const picker = page.getByRole('combobox', {name:'Ranking method'});
    const steps = $('#capacity-steps li');
    const gains = () => $('#capacity-steps dd:nth-of-type(2)').allTextContents();
    const checkWidth = async () => assert.deepEqual(await page.evaluate(() =>
      [...document.querySelectorAll('html, #capacity, #capacity-steps, #capacity-steps li, #capacity-steps dl')]
        .filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.tagName)), []);
    if (portable) assert.match(await page.title(), /Offline/);
    else assert.equal(await $('a[download]').getAttribute('href'), './fraud-lab-offline.html');
    assert.match(await $('#release-sha').innerText(), /^[a-f0-9]{40}$/);
    assert.match(await $('#benchmark-source').getAttribute('href'), /a8df429755fd850419e8b6b0ef52a48382d267ef/);
    assert.equal(await steps.count(), 2);
    assert.deepEqual(await gains(), ['14','0']);
    assert.deepEqual(await steps.last().locator('dd').allTextContents(), ['213','0','213','0.0%']);
    await checkWidth();
    await picker.focus();
    await picker.press('ArrowDown');
    assert.equal(await picker.inputValue(), 'logistic');
    assert.deepEqual(await gains(), ['15','2']);
    await $('[data-budget="100"]').click();
    await $('[data-metric="precision"]').click();
    assert.equal(await $('#review-count').innerText(), '422');
    assert.equal(await picker.inputValue(), 'logistic');
    await $('[data-dataset="handbook"]').click();
    await $('[data-budget="0_5_percent"]').click();
    assert.equal(await $('#review-count').innerText(), '2,044');
    assert.match(await $('#capacity-note').innerText(), /varies by day/);
    assert.equal(await picker.locator('option').count(), 6);
    assert.deepEqual(await gains(), ['149','70','65']);
    await picker.selectOption('xgboost-e');
    assert.deepEqual(await gains(), ['164','112','84']);
    await $('#theme-switch').click();
    await checkWidth();
    await $('[data-dataset="ulb"]').click();
    assert.equal(await picker.inputValue(), 'logistic');
    await $('[data-dataset="handbook"]').click();
    assert.equal(await picker.inputValue(), 'xgboost-e');
    await $('#population').fill('375');
    await $('#prevalence').fill('9.2');
    assert.equal(await $('#estimated-fraud').innerText(), '35');
    await $('#population').fill('5000');
    await $('#prevalence').fill('100');
    await $('#recall').fill('0.57');
    assert.equal(await $('#estimated-found').innerText(), '29');
    await $('#slots').fill('0');
    assert.equal(await $('#estimated-found').innerText(), '0');
    await $('#slots').fill('-1');
    assert.equal(await $('#estimated-found').innerText(), '—');
    assert.deepEqual(errors, []);
    console.log((portable ? 'Offline' : 'Site') + ' passed at ' + width + 'px: keyboard, tiers, separate daily fraction, keyboard state, theme, layout and simulator');
    await page.close();
  }
} finally {
  await browser.close();
}
