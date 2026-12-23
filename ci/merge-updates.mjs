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
import { trainArm, updateDistance } from '../brain/feed.js';
import { weight, weightedMedian, pickRechecks, record, ban, capReputation } from './reputation.mjs';
import { args, loadStages, loadCreature, saveCreature, loadLineage, bothExams, lessonText, examSeed, gateNoise, SETTINGS, WORK, log } from './common.mjs';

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
const rep = meta.reputation || {};
const valid = [];

if (stages[stage].warmup) {
  for (let i = 0; i < items.length; i++) reject('warm-up');
} else {
  for (const { body } of items) {
    let u;
    try { u = typeof body === 'string' ? JSON.parse(body) : body; } catch { reject('bad-json'); continue; }
    if (!u || u.gen !== meta.gen || u.hemisphere !== meta.awake || (u.sleeps !== undefined && u.sleeps !== meta.sleeps)) { reject('stale'); continue; }
    if (u.who && rep[u.who] && rep[u.who].banned) { reject('banned'); continue; }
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
    valid.push({ u, delta });
  }
}

// Teacher lessons must never contain exam text: every 32-character window of a lesson is checked
// against every held-out block (which only CI can see), and an overlap rejects the update.
const LEAK = 32;
let leakIndex = null;
function examWindows() {
  if (leakIndex) return leakIndex;
  leakIndex = new Set();
  for (const st of stages) {
    if (st.warmup) continue;
    let prev = 0;
    const held = [];
    for (const [s0, e0] of st.train) { if (s0 > prev) held.push([prev, s0]); prev = e0; }
    if (prev < st.tokens.length) held.push([prev, st.tokens.length]);
    for (const [a, b] of held) {
      const text = B.decode(st.tokens.subarray(a, b));
      for (let i = 0; i + LEAK <= text.length; i++) leakIndex.add(text.slice(i, i + LEAK));
    }
  }
  return leakIndex;
}
function leaksExam(text) {
  const idx = examWindows();
  const t = B.decode(B.encode(text));
  for (let i = 0; i + LEAK <= t.length; i++) if (idx.has(t.slice(i, i + LEAK))) return true;
  return false;
}
report.teachers = {};
for (let i = valid.length - 1; i >= 0; i--) {
  const u = valid[i].u;
  if (typeof u.text !== 'string') continue;
  if (!(typeof u.who === 'string' && Number.isInteger(u.seed) && Number.isInteger(u.steps))) { reject('unverifiable-text'); valid.splice(i, 1); continue; }
  if (leaksExam(u.text)) { reject('exam-leak'); ban(rep, u.who); valid.splice(i, 1); continue; }
  const label = typeof u.teacher === 'string' ? u.teacher : 'unnamed';
  report.teachers[label] = (report.teachers[label] || 0) + 1;
}

// Re-computation checks: re-train a secret sample of checkable updates from their seed.
const checkable = valid.filter((v) => typeof v.u.who === 'string' && Number.isInteger(v.u.seed) && Number.isInteger(v.u.steps));
const bannedNow = new Set();
report.rechecks = [];
if (checkable.length) {
  const lesson = lessonText(stages[stage], SETTINGS.lessonChars, B.rng(meta.gen * 13 + meta.sleeps * 7 + 3));
  // OCTOPHIN_RECHECK_ALL is for tests only; it is refused in CI.
  const all = process.env.OCTOPHIN_RECHECK_ALL === '1' && process.env.CI !== 'true';
  const none = process.env.OCTOPHIN_SWARM_CONTROL === '1' && process.env.CI !== 'true';
  // teacher updates are always re-checked first (they bring their own text), then a secret sample
  const taught = checkable.map((v, i) => (typeof v.u.text === 'string' ? i : -1)).filter((i) => i >= 0);
  const sampled = pickRechecks(checkable.length, { key: examSeed(), salt: `${meta.gen}:${meta.sleeps}`, frac: SETTINGS.recheckFrac, max: SETTINGS.recheckMax });
  const TEACHER_CHECKS = 20;
  for (const i of taught.slice(TEACHER_CHECKS)) { reject('teacher-queue-full'); checkable[i].skip = true; }
  const picks = none ? [] : all ? checkable.map((_, i) => i) : [...new Set([...taught.slice(0, TEACHER_CHECKS), ...sampled])].filter((i) => !checkable[i].skip);
  for (const i of picks) {
    const { u } = checkable[i];
    const again = trainArm(creature, meta.awake, meta.gen, typeof u.text === 'string' ? u.text : lesson, { seed: u.seed, steps: Math.min(u.steps, 200_000) }).update;
    const distance = again.arm === u.arm ? updateDistance(again, u) : Infinity;
    const ok = distance <= SETTINGS.recheckTolerance;
    report.rechecks.push({ arm: u.arm, steps: u.steps, distance: Number.isFinite(distance) ? +distance.toFixed(4) : null, reproduced: ok });
    if (!ok) { ban(rep, u.who); bannedNow.add(u.who); }
    log(`recheck of an arm ${u.arm} update (${u.steps} steps): distance ${distance}, ${ok ? 'reproduced' : 'did NOT reproduce: contributor banned'}`);
  }
}
for (const v of valid) {
  if (v.skip) continue; // a teacher update over this cycle's re-check cap: never merged unverified
  if (v.u.who && bannedNow.has(v.u.who)) { reject('recheck-failed'); continue; }
  if (!byArm.has(v.u.arm)) byArm.set(v.u.arm, []);
  // only checkable updates (key, seed and steps) can earn or use a track record
  const canCheck = typeof v.u.who === 'string' && Number.isInteger(v.u.seed) && Number.isInteger(v.u.steps);
  // OCTOPHIN_SWARM_CONTROL (experiments only, refused in CI): every update weighs the same
  const flat = process.env.OCTOPHIN_SWARM_CONTROL === '1' && process.env.CI !== 'true';
  byArm.get(v.u.arm).push({ delta: v.delta, steps: Number.isInteger(v.u.steps) ? v.u.steps : 0, who: canCheck ? v.u.who : null, w: flat ? 1 : canCheck ? weight(rep, v.u.who) : Math.min(0.5, weight(rep, v.u.who)) });
}

const before = bothExams(creature.hemis[meta.awake], stages, stage);
for (const [arm, entries] of [...byArm].sort((x, y) => x[0] - y[0])) {
  const deltas = entries.map((e) => e.delta), ws = entries.map((e) => e.w);
  const size = deltas[0].length, agg = new Float32Array(size), col = new Array(deltas.length);
  const wsum = ws.reduce((t, w) => t + w, 0) || 1;
  for (let i = 0; i < size; i++) {
    if (deltas.length >= 3) {
      // coordinate-wise median, weighted by each contributor's track record
      for (let k = 0; k < deltas.length; k++) col[k] = deltas[k][i];
      agg[i] = weightedMedian(col, ws);
    } else {
      let s = 0;
      for (let k = 0; k < deltas.length; k++) s += deltas[k][i] * ws[k];
      agg[i] = s / wsum;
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
  const noisyGainA = gainA + gateNoise(`merge:${meta.gen}:${meta.sleeps}:${arm}`);
  const ok = noisyGainA >= SETTINGS.mergeMinGain && okB && okStages && okConsistent;
  const why = ok ? 'accepted' : noisyGainA < SETTINGS.mergeMinGain ? 'no-gain' : !okB ? 'worse-on-B' : !okStages ? 'forgetting' : 'inconsistent';
  report.arms[arm] = { contributors: deltas.length, beforeA: current.A.mean, afterA: t.A.mean, beforeB: current.B.mean, afterB: t.B.mean, accepted: ok, reason: why };
  if (ok) { creature.hemis[meta.awake] = trial; report.acceptedSteps = (report.acceptedSteps || 0) + entries.reduce((t, e) => t + e.steps, 0); }
  for (const e of entries) record(rep, e.who, ok);
  log(`arm ${arm}: ${deltas.length} contributors, A ${current.A.mean} -> ${t.A.mean}, B ${current.B.mean} -> ${t.B.mean}: ${why}`);
}
const after = bothExams(creature.hemis[meta.awake], stages, stage);
report.before = { A: before.A.mean, B: before.B.mean };
report.after = { A: after.A.mean, B: after.B.mean };
if (meta.reputation || Object.keys(rep).length) meta.reputation = capReputation(rep, SETTINGS.reputationCap);
report.contributors = Object.keys(rep).length;
// Like selection, a merge on a lesson the creature has not yet trained on (no generation on it in
// the lineage) is exempt from the jump rule: its first learning is expected to be large.
const firstOnLesson = !loadLineage().events.some((e) => e.stage === stage && e.fitness && e.event !== 'sleep' && e.event !== 'new-stage');
const why = surprise({ beforeB: before.B.mean, afterB: after.B.mean, warmup: stages[stage].warmup, firstOnLesson, jump: SETTINGS.pauseJump });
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
