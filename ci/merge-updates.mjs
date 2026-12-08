// Collects arm updates that visitors' browsers trained, defends against bad or malicious
// ones, and merges an arm's update into the awake hemisphere only if it measurably makes
// the creature smarter on the secret exams:
//   * exam A must improve by at least mergeMinGain,
//   * exam B must not get worse,
//   * no lesson seen so far may get worse by more than mergeStageTolerance (no forgetting),
//   * the gain must be consistent across the two exams: real learning improves A and B by
//     similar amounts, memorising one exam improves it alone. A gain on A larger than
//     mergeConsistency x the gain on B (+ mergeConsistencySlack) is rejected as overfitting.
// Updates are clipped in size and combined with a coordinate-wise median when there are
// three or more for the same arm. While the creature is on its warm-up lesson, nothing
// is merged (the warm-up text is too short to examine honestly).
//
//   RELAY_URL=https://... RELAY_TOKEN=... node ci/merge-updates.mjs
//   node ci/merge-updates.mjs --file updates.json        (offline testing)
import fs from 'node:fs';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { isPaused, pause, surprise } from './pause.mjs';
import { args, loadStages, loadCreature, saveCreature, bothExams, SETTINGS, WORK, log } from './common.mjs';

const a = args();
const relay = (process.env.RELAY_URL || '').replace(/\/+$/, ''), token = process.env.RELAY_TOKEN || '';
const reportFile = path.join(WORK, 'merge.json');
fs.mkdirSync(WORK, { recursive: true });
const finish = (report) => { fs.writeFileSync(reportFile, JSON.stringify(report)); };

const creature = loadCreature();
if (!creature) { log('no creature yet; nothing to merge'); finish({ received: 0, note: 'unborn' }); process.exit(0); }
const { meta } = creature;
if (isPaused(meta)) { log('paused: merging nothing until a person resumes the creature'); finish({ received: 0, note: 'paused' }); process.exit(0); }
const stages = loadStages();
const stage = Math.min(meta.stage, stages.length - 1);

let items = [];
if (a.file) items = JSON.parse(fs.readFileSync(a.file, 'utf8'));
else if (relay && token) {
  try {
    const res = await fetch(`${relay}/api/updates`, { headers: { Authorization: `Bearer ${token}` } });
    if (!res.ok) { log('relay answered', res.status, '- skipping merge'); finish({ received: 0, note: `relay ${res.status}` }); process.exit(0); }
    items = await res.json();
  } catch (e) { log('relay unreachable:', e.message, '- skipping merge'); finish({ received: 0, note: 'relay unreachable' }); process.exit(0); }
} else { log('no relay configured; skipping merge'); finish({ received: 0, note: 'no relay' }); process.exit(0); }
log(`received ${items.length} updates`);

const report = { received: items.length, rejected: {}, arms: {} };
const reject = (why) => { report.rejected[why] = (report.rejected[why] || 0) + 1; };
const awake0 = creature.hemis[meta.awake];
const L = B.layout(awake0.cfg);
const byArm = new Map();

if (stages[stage].warmup) {
  for (let i = 0; i < items.length; i++) reject('warm-up');
} else {
  for (const { body } of items) {
    let u;
    try { u = typeof body === 'string' ? JSON.parse(body) : body; } catch { reject('bad-json'); continue; }
    if (!u || u.gen !== meta.gen || u.hemisphere !== meta.awake) { reject('stale'); continue; }
    if (!Number.isInteger(u.arm) || u.arm < 0 || u.arm >= awake0.cfg.A) { reject('bad-arm'); continue; }
    const size = L.arms[u.arm].end - L.arms[u.arm].start;
    let q;
    try { const bytes = B.base64ToBytes(String(u.q)); q = new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length); } catch { reject('bad-data'); continue; }
    if (q.length !== size) { reject('bad-size'); continue; }
    if (!(typeof u.scale === 'number' && u.scale > 0 && u.scale < SETTINGS.mergeMaxScale)) { reject('bad-scale'); continue; }
    const delta = B.dequantize(q, u.scale);
    let norm = 0;
    for (const v of delta) norm += v * v;
    norm = Math.sqrt(norm);
    if (!Number.isFinite(norm)) { reject('bad-data'); continue; }
    if (norm > SETTINGS.mergeMaxNorm) for (let i = 0; i < delta.length; i++) delta[i] *= SETTINGS.mergeMaxNorm / norm;
    if (!byArm.has(u.arm)) byArm.set(u.arm, []);
    byArm.get(u.arm).push(delta);
  }
}

const before = bothExams(creature.hemis[meta.awake], stages, stage);
for (const [arm, deltas] of [...byArm].sort((x, y) => x[0] - y[0])) {
  const size = deltas[0].length, agg = new Float32Array(size), col = new Float32Array(deltas.length);
  for (let i = 0; i < size; i++) {
    if (deltas.length >= 3) {
      for (let k = 0; k < deltas.length; k++) col[k] = deltas[k][i];
      col.sort();
      const m = deltas.length >> 1;
      agg[i] = deltas.length % 2 ? col[m] : (col[m - 1] + col[m]) / 2;
    } else {
      let s = 0;
      for (const d of deltas) s += d[i];
      agg[i] = s / deltas.length;
    }
  }
  const current = bothExams(creature.hemis[meta.awake], stages, stage);
  const trial = B.cloneBrain(creature.hemis[meta.awake]);
  const slice = B.armSlice(trial, arm);
  for (let i = 0; i < size; i++) slice[i] += agg[i];
  const t = bothExams(trial, stages, stage);
  const gainA = current.A.mean - t.A.mean;
  const okB = t.B.mean <= current.B.mean;
  const okStages = t.A.perStage.every((v, s) => v <= current.A.perStage[s] + SETTINGS.mergeStageTolerance);
  const gainB = current.B.mean - t.B.mean;
  const okConsistent = gainA <= SETTINGS.mergeConsistency * Math.max(gainB, 0) + SETTINGS.mergeConsistencySlack;
  const ok = gainA >= SETTINGS.mergeMinGain && okB && okStages && okConsistent;
  const why = ok ? 'accepted' : gainA < SETTINGS.mergeMinGain ? 'no-gain' : !okB ? 'worse-on-B' : !okStages ? 'forgetting' : 'inconsistent';
  report.arms[arm] = { contributors: deltas.length, beforeA: current.A.mean, afterA: t.A.mean, beforeB: current.B.mean, afterB: t.B.mean, accepted: ok, reason: why };
  if (ok) creature.hemis[meta.awake] = trial;
  log(`arm ${arm}: ${deltas.length} contributors, A ${current.A.mean} -> ${t.A.mean}, B ${current.B.mean} -> ${t.B.mean}: ${why}`);
}
const after = bothExams(creature.hemis[meta.awake], stages, stage);
report.before = { A: before.A.mean, B: before.B.mean };
report.after = { A: after.A.mean, B: after.B.mean };
const why = surprise({ beforeB: before.B.mean, afterB: after.B.mean, warmup: stages[stage].warmup, jump: SETTINGS.pauseJump });
if (why) {
  pause(meta, { reason: `merge-${why}`, gen: meta.gen, beforeB: before.B.mean, afterB: after.B.mean });
  report.paused = meta.paused.reason;
  log(`PAUSED: browser merge moved exam B ${before.B.mean} -> ${after.B.mean}; a person must resume it`);
}
saveCreature(creature);
finish(report);

// Tell the relay these updates are processed (accepted or not).
if (!a.file && items.length) {
  try {
    const res = await fetch(`${relay}/api/ack`, {
      method: 'POST', headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ keys: items.map((i) => i.key) }),
    });
    if (!res.ok) log('relay ack failed:', res.status);
  } catch (e) { log('relay ack failed:', e.message); }
}
