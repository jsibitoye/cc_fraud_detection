import { execFileSync } from 'node:child_process';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { datasets } from '../evidence.js';

for (const [name, dataset] of Object.entries(datasets)) {
  if (!Number.isInteger(dataset.periods) || dataset.periods < 1) {
    throw new Error(`${name} has an invalid observation window count`);
  }
  if (!dataset.budgets[dataset.defaultBudget]) {
    throw new Error(`${name} has no default budget`);
  }
  for (const { reviews, matches } of Object.values(dataset.budgets)) {
    if (!Number.isInteger(reviews) || reviews <= 0 || reviews > dataset.transactions) {
      throw new Error(`${name} has an invalid review capacity`);
    }
    for (const [policy, count] of Object.entries(matches)) {
      if (!Number.isFinite(count) || count < 0 || count > Math.min(reviews, dataset.fraud)) {
        throw new Error(`${name} has an invalid capture count for ${policy}`);
      }
    }
  }
}

const directory = new URL('../', import.meta.url);
const output = new URL('dist/', directory);
const revision = process.env.RENDER_GIT_COMMIT || execFileSync('git', ['rev-parse', 'HEAD'], {
  cwd: directory, encoding: 'utf8',
}).trim();
const evidenceRevision = 'a8df429755fd850419e8b6b0ef52a48382d267ef';
for (const sha of [revision, evidenceRevision]) {
  if (!/^[a-f0-9]{40}$/.test(sha)) throw new Error('Expected a full Git commit for the release and evidence');
}

await mkdir(output, { recursive: true });
await Promise.all(['styles.css', 'evidence.js', 'favicon.png'].map((file) =>
  copyFile(new URL(file, directory), new URL(file, output))));
await Promise.all(['index.html', 'app.js'].map(async (file) => {
  const source = await readFile(new URL(file, directory), 'utf8');
  const stamped = source
    .replace(/cc_fraud_detection\/(blob|tree)\/main\//g, `cc_fraud_detection/$1/${evidenceRevision}/`)
    .replaceAll('RELEASE_REVISION', revision);
  await writeFile(new URL(file, output), stamped);
}));
console.log(`Built Fraud Intelligence Research Lab in dashboard/dist at ${revision}`);
