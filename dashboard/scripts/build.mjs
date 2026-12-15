import { execFileSync } from 'node:child_process';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { checkedEvidence, evidenceRevision } from './evidence-integrity.mjs';
import { compareTiers } from '../capacity.js';

const source = await checkedEvidence();
const { datasets } = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));

for (const [name, dataset] of Object.entries(datasets)) {
  if (!Number.isInteger(dataset.periods) || dataset.periods < 1) {
    throw new Error(`${name} has an invalid observation window count`);
  }
  if (!dataset.budgets[dataset.defaultBudget]) {
    throw new Error(`${name} has no default budget`);
  }
  for (const policy of Object.keys(dataset.budgets[dataset.defaultBudget].matches)) {
    if (policy !== 'random') compareTiers(name, dataset, policy);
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
for (const sha of [revision, evidenceRevision]) {
  if (!/^[a-f0-9]{40}$/.test(sha)) throw new Error('Expected a full Git commit for the release and evidence');
}

await mkdir(output, { recursive: true });
await writeFile(new URL('evidence.js', output), source);
await Promise.all(['styles.css', 'capacity.js', 'favicon.png'].map((file) =>
  copyFile(new URL(file, directory), new URL(file, output))));
await Promise.all(['index.html', 'app.js'].map(async (file) => {
  const source = await readFile(new URL(file, directory), 'utf8');
  const stamped = source
    .replace(/cc_fraud_detection\/(blob|tree)\/main\//g, `cc_fraud_detection/$1/${evidenceRevision}/`)
    .replaceAll('RELEASE_REVISION', revision);
  await writeFile(new URL(file, output), stamped);
}));
// Keep the browser version and the portable edition on the same release.
// Use data URLs for modules so a local file can open without a web server.
const outputFile = file => new URL(file, output);
const embed = async (file, type) => 'data:' + type + ';base64,' +
  (await readFile(outputFile(file))).toString('base64');
const marker = '<!-- OFFLINE_LAB -->';
const html = await readFile(outputFile('index.html'), 'utf8');
if (!html.includes(marker)) throw new Error('Expected offline download location');
const download = '<a href="./fraud-lab-offline.html" download>Download offline lab ↓</a>';
let app = await readFile(outputFile('app.js'), 'utf8');
for (const file of ['capacity.js', 'evidence.js']) {
  app = app.replace("'./" + file + "'", "'" + await embed(file, 'text/javascript') + "'");
}
const offline = html
  .replace(marker, '<span>Offline edition · Study links require internet</span>')
  .replace('<title>', '<title>Offline · ')
  .replace('Two evaluation benchmarks', 'Offline edition')
  .replace('./styles.css', await embed('styles.css', 'text/css'))
  .replace('./favicon.png', await embed('favicon.png', 'image/png'))
  .replace('./app.js', 'data:text/javascript;base64,' + Buffer.from(app).toString('base64'));
if (/(?:href|src)="\.\//.test(offline) || /from ['"]\.\//.test(app)) {
  throw new Error('The offline edition has a relative dependency');
}
await writeFile(outputFile('fraud-lab-offline.html'), offline);
await writeFile(outputFile('index.html'), html.replace(marker, download));
console.log(`Built Fraud Intelligence Research Lab in dashboard/dist at ${revision}`);
