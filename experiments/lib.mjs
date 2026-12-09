// Shared helpers for the roadmap experiments: result files and the public scorecard.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const RESULTS = process.env.OCTOPHIN_RESULTS ? path.resolve(process.env.OCTOPHIN_RESULTS) : path.join(ROOT, 'results');

export function commit() {
  try { return execFileSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim(); }
  catch { return 'unknown'; }
}

export function examKey() {
  return (process.env.EXAM_SEED || '').length >= 32 ? 'secret' : 'development';
}

export function writeResult(phase, result) {
  fs.mkdirSync(RESULTS, { recursive: true });
  const file = path.join(RESULTS, typeof phase === 'number' ? `phase${phase}.json` : `${String(phase).replace(/^-/, '')}.json`);
  fs.writeFileSync(file, `${JSON.stringify(result, null, 1)}\n`);
  return file;
}

// Records one gate's latest measurement in results/gates.json (status: pending | pass | fail).
export function updateGate(phase, latest, status) {
  if (!['pending', 'pass', 'fail'].includes(status)) throw new Error(`bad gate status ${status}`);
  const file = path.join(RESULTS, 'gates.json');
  const gates = JSON.parse(fs.readFileSync(fs.existsSync(file) ? file : path.join(ROOT, 'results', 'gates.json'), 'utf8'));
  const g = gates.gates.find((x) => x.phase === phase);
  if (!g) throw new Error(`no gate for phase ${phase}`);
  g.latest = latest;
  g.status = status;
  gates.updated = new Date().toISOString();
  fs.mkdirSync(RESULTS, { recursive: true });
  fs.writeFileSync(file, `${JSON.stringify(gates, null, 1)}\n`);
  return g;
}

export const round = (v, d = 4) => +Number(v).toFixed(d);

export function args() {
  const out = {};
  const a = process.argv.slice(2);
  for (let i = 0; i < a.length; i++) if (a[i].startsWith('--')) out[a[i].slice(2)] = a[i + 1] && !a[i + 1].startsWith('--') ? a[++i] : 'true';
  return out;
}
