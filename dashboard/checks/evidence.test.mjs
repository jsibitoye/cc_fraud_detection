import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { access, cp, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { checkedEvidence, readReports } from '../scripts/evidence-integrity.mjs';

test('the two inputs match their manifest and reproduce the pinned compact module', async () => {
  assert.equal((await readReports()).length, 2);
  assert.ok((await checkedEvidence()).includes('export const datasets'));
  execFileSync(process.execPath, ['scripts/extract-evidence.mjs', '--check'], {cwd: new URL('../', import.meta.url)});
});

async function isolate(t) {
  const tmp = await mkdtemp(join(tmpdir(), 'fraud-aggregate-'));
  t.after(() => rm(tmp, {recursive:true, force:true}));
  const cwd = join(tmp, 'dashboard');
  await cp(new URL('../', import.meta.url), cwd, {
    recursive:true, filter: path => !/[\\/]dist$/.test(path),
  });
  return cwd;
}

test('standalone build accepts CRLF but rejects a plausible edit before executing or distributing it', async t => {
  const cwd = await isolate(t);
  const file = join(cwd, 'evidence.js');
  const original = await checkedEvidence();
  const build = () => execFileSync(process.execPath, ['scripts/build.mjs'], {
    cwd, env: {...process.env, RENDER_GIT_COMMIT:'1'.repeat(40)}, stdio:'pipe',
  });
  await writeFile(file, original.replaceAll('\n','\r\n'));
  build();
  assert.equal(await readFile(join(cwd, 'dist/evidence.js'), 'utf8'), original);
  await rm(join(cwd, 'dist'), {recursive:true});
  for (const changed of [original.replace('"catboost": 42', '"catboost": 43'),
      'throw Error("module was evaluated");\n' + original]) {
    await writeFile(file, changed);
    assert.throws(build, /Dashboard evidence fingerprint mismatch/);
    await assert.rejects(access(join(cwd, 'dist/evidence.js')), {code:'ENOENT'});
  }
});

test('an edit outside the fields displayed on the dashboard still fails the source check', async t => {
  const cwd = await isolate(t);
  for (const dir of ['independent_ulb_2026_12_05','handbook_2026_12_05']) {
    const file = 'reports/' + dir + '/benchmark-result.json';
    await cp(new URL('../../' + file, import.meta.url), join(cwd, '..', file));
  }
  const file = join(cwd, '../reports/handbook_2026_12_05/benchmark-result.json');
  const report = JSON.parse(await readFile(file, 'utf8'));
  await writeFile(file, JSON.stringify({...report, unused:true}));
  assert.throws(() => execFileSync(process.execPath, ['scripts/extract-evidence.mjs','--check'],
    {cwd, stdio:'pipe'}), /Evidence manifest mismatch/);
});
