// Phase 6 harness: scale the swarm.
// 1. Simulation (measurable now): rounds of honest contributors and cheaters go through the
//    real merge (ci/merge-updates.mjs). Cheaters claim a seed and step count they did not run
//    and send poisoned numbers (trained against the lesson). Treatment: reputation-weighted
//    median and secret re-computation checks; control: the same swarm with neither.
// 2. Live curve: exam B against cumulative contributed compute (steps of accepted browser
//    updates) from the creature's lineage. The gate needs 8 weeks of live data and stays
//    pending until then.
//
//   node experiments/phase6.mjs --quick [--lineage path/to/lineage.json]
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import * as B from '../brain/brain.js';
import { trainArm } from '../brain/feed.js';
import { ROOT, args, commit, examKey, round, updateGate, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = { rounds: quick ? 4 : 12, honest: 4, cheaters: quick ? 3 : 4, honestSteps: quick ? 60 : 300, warmSteps: 400, seed: 1 };

export function liveCurve(events) {
  let compute = 0;
  const points = [];
  for (const e of events) {
    if (e.browserMerge && e.browserMerge.acceptedSteps) compute += e.browserMerge.acceptedSteps;
    if (e.report && typeof e.report.mean === 'number') points.push({ time: e.time, compute, examB: e.report.mean });
  }
  return points;
}

// "Rising" in the gate's sense: exam B improves (falls) as contributed compute grows.
export function rising(points) {
  const withCompute = points.filter((p) => p.compute > 0);
  if (withCompute.length < 3) return null;
  const n = withCompute.length, mx = withCompute.reduce((t, p) => t + p.compute, 0) / n, my = withCompute.reduce((t, p) => t + p.examB, 0) / n;
  let sxy = 0, sxx = 0;
  for (const p of withCompute) { sxy += (p.compute - mx) * (p.examB - my); sxx += (p.compute - mx) ** 2; }
  return sxx > 0 ? sxy / sxx < 0 : null;
}

function simulate(control) {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-swarm-'));
  const env = { ...process.env, OCTOPHIN_WORK: work, CI: '', ...(control ? { OCTOPHIN_SWARM_CONTROL: '1' } : {}) };
  return import(`../ci/common.mjs?swarm=${control}`).then((C) => {
    const stages = C.loadStages();
    const c = C.newCreature();
    c.meta.stage = 1;
    const t = new B.Trainer(c.hemis.L, { lr: 4e-3 });
    const s = C.makeSampler(stages, 1, 0, B.rng(1));
    for (let i = 0; i < P.warmSteps; i++) { const [tk, ps] = s(32); t.step(tk, ps); }
    fs.mkdirSync(work, { recursive: true });
    fs.writeFileSync(path.join(work, 'creature.bin'), B.serializeCreature(c));
    const rand = B.rng(P.seed * 17 + 3);
    const curve = [];
    const banned = new Set();
    for (let r = 0; r < P.rounds; r++) {
      const cur = B.deserializeCreature(fs.readFileSync(path.join(work, 'creature.bin')));
      const lesson = C.lessonText(stages[1], C.SETTINGS.lessonChars, B.rng(cur.meta.gen * 13 + cur.meta.sleeps * 7 + 3));
      const items = [];
      for (let h = 0; h < P.honest; h++) {
        const u = trainArm(cur, 'L', cur.meta.gen, lesson, { seed: Math.floor(rand() * 2 ** 31), steps: P.honestSteps }).update;
        items.push({ key: `h${r}${h}`, body: JSON.stringify({ ...u, sleeps: cur.meta.sleeps, who: `${'a'.repeat(30)}${String(h).padStart(2, '0')}` }) });
      }
      for (let k = 0; k < P.cheaters; k++) {
        // poison: honest-looking training, then the change is reversed and doubled; the claimed seed is a lie
        const u = trainArm(cur, 'L', cur.meta.gen, lesson, { seed: Math.floor(rand() * 2 ** 31), steps: P.honestSteps, arm: 0 }).update;
        const q = B.base64ToBytes(u.q);
        const flipped = new Int8Array(q.length).map((_, i) => -Math.max(-127, Math.min(127, ((q[i] << 24) >> 24) * 2)));
        items.push({ key: `c${r}${k}`, body: JSON.stringify({ ...u, q: B.bytesToBase64(flipped), seed: u.seed + 1, sleeps: cur.meta.sleeps, who: `${'b'.repeat(30)}${String(k).padStart(2, '0')}` }) });
      }
      const f = path.join(work, `round-${r}.json`);
      fs.writeFileSync(f, JSON.stringify(items));
      execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', f], { env, stdio: 'pipe' });
      const rep = JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8'));
      const after = B.deserializeCreature(fs.readFileSync(path.join(work, 'creature.bin')));
      for (const [who, v] of Object.entries(after.meta.reputation || {})) if (v.banned) banned.add(who);
      curve.push({ round: r + 1, examB: rep.after?.B ?? null, accepted: Object.values(rep.arms || {}).filter((x) => x.accepted).length, rechecks: (rep.rechecks || []).length, cheatersBanned: [...banned].filter((w) => w.startsWith('b')).length });
      console.log(`[${control ? 'control' : 'reputation+rechecks'}] round ${r + 1}: exam B ${rep.after?.B}, banned cheaters ${curve.at(-1).cheatersBanned}`);
    }
    return { curve, finalB: curve.at(-1).examB, cheatersBanned: curve.at(-1).cheatersBanned };
  });
}

if (process.argv[1] && process.argv[1].endsWith('phase6.mjs')) {
  process.env.EXAM_SEED ||= '';
  const t0 = Date.now();
  const treatment = await simulate(false);
  const control = await simulate(true);
  let events = [];
  if (a.lineage && fs.existsSync(a.lineage)) events = JSON.parse(fs.readFileSync(a.lineage, 'utf8')).events || [];
  const points = liveCurve(events);
  const first = points.find((p) => p.compute > 0);
  const weeks = first ? (Date.now() - Date.parse(first.time)) / (7 * 24 * 3600 * 1000) : 0;
  const up = rising(points);
  const status = weeks >= 8 && up !== null ? (up ? 'pass' : 'fail') : 'pending';
  const result = {
    phase: 6, name: 'Scale the swarm', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(), examKey: examKey(),
    settings: P, seconds: Math.round((Date.now() - t0) / 1000),
    simulation: { treatment: { arm: 'reputation-weighted median + secret re-checks', ...treatment }, control: { arm: 'same swarm, plain median, no re-checks', ...control } },
    live: { points: points.length, weeksOfData: round(weeks, 2), rising: up },
    gate: { status, why: status === 'pending' ? 'needs 8 weeks of live browser contributions' : 'slope of exam B against contributed compute' },
  };
  console.log(`wrote ${writeResult(6, result)}`);
  updateGate(6, `simulated swarm: exam B ${treatment.finalB} with reputation and re-checks vs ${control.finalB} without; live: ${points.length} points over ${round(weeks, 1)} weeks`, status);
  console.log('gate 6:', status);
}
