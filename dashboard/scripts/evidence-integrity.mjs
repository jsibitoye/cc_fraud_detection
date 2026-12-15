import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';

export const evidenceRevision = 'a8df429755fd850419e8b6b0ef52a48382d267ef';
const fingerprint = '902758e9c64c615ad668a5cda1cb26f11aca1aa80002f60a45d486833a571340';
const digest = bytes => createHash('sha256').update(bytes).digest('hex');

// The hosted site builds from dashboard/ alone. Check before loading JS,
// then copy the exact checked source, even if the file subsequently changes.
export async function checkedEvidence() {
  const source = (await readFile(new URL('../evidence.js', import.meta.url), 'utf8')).replace(/\r\n/g, '\n');
  if (digest(source) !== fingerprint) throw new Error('Dashboard evidence fingerprint mismatch');
  return source;
}

export async function readReports() {
  const manifest = JSON.parse(await readFile(new URL('../evidence-manifest.json', import.meta.url), 'utf8'));
  if (manifest.evidence_revision !== evidenceRevision) throw new Error('Unexpected source revision');
  return Promise.all([
    'reports/independent_ulb_2026_12_05/benchmark-result.json',
    'reports/handbook_2026_12_05/benchmark-result.json',
  ].map(async path => {
    const entries = manifest.artifacts.filter(entry => entry.path === path);
    const source = (await readFile(new URL('../../' + path, import.meta.url), 'utf8')).replace(/\r\n/g, '\n');
    if (entries.length !== 1 || entries[0].bytes !== Buffer.byteLength(source) ||
        entries[0].sha256 !== digest(source)) throw new Error('Evidence manifest mismatch for ' + path);
    return JSON.parse(source);
  }));
}
