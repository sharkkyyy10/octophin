// Ladder: a creature that learns from no books at all, only from generated maths, physics and
// chemistry tasks that never run out and never repeat. Difficulty follows the creature: each family
// starts at size 1 and climbs one rung (up to size 8) when the creature passes a probe at its
// current rung. Half of each batch is at the rung, half reviews the sizes below it. The control is
// the same creature trained for the same time on fixed sizes 1-4.
//
// The probe has its own seed; the sealed test (another seed, never used for decisions) scores every
// size from 1 to 8, so it shows how far up each creature can go. Answers are programs run by the
// strict calculator (or plain answers with --mode direct).
//
// --grow 8 adds neurogenesis: when no family climbs for two probes in a row, the arm the gate
// relies on most splits in two (optimiser memory carried over), up to that many arms. Bigger
// creatures take longer per step, and the budget is training time, so growth is not free.
//
// --k 2 makes the creature sparse: only the 2 arms the gate trusts most run for each character
// and only they are updated (lazy optimiser), so a creature with many arms (--A 45 at H 1024 is
// about 100M weights) costs about as much per step as one with 2. --mode bindall points at every
// number in the question, formula counts included.
//
//   node experiments/ladder.mjs --curriculum ladder|fixed [--mode program] [--minutes 120] [--seed 1] [--probeEvery 5] [--pass 0.8] [--k 2 --A 45 --H 1024] [--name tag]
//   OCTOPHIN_SAVE=<file prefix> also writes the trained weights
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { writeFloats } from '../brain/save.js';
import { growBusiestArm } from '../brain/grow.js';
import { forwardSparse, SparseTrainer } from '../brain/sparse.js';
import { SCIENCE, SCIENCE_MAX, SCIENCE_LARGEST, makeScience, makeScienceLarger } from '../world/science.js';
import { programFor, bindAllProgramFor, questionRuns, programAnswer, PROGRAM_MAX } from '../world/programs.js';
import { answer as answerDense } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = {
  curriculum: a.curriculum, mode: a.mode || 'program', minutes: Number(a.minutes || 120), H: Number(a.H || 256), A: Number(a.A || 2),
  n: Number(a.n || 128), seed: Number(a.seed || 1), grow: Number(a.grow || 0), k: Number(a.k || 0), batch: 32, lr: 1e-3, probeEvery: Number(a.probeEvery || 5), probePer: 10, pass: a.pass === undefined ? 0.8 : Number(a.pass),
};
if (!['ladder', 'fixed'].includes(P.curriculum)) throw new Error('--curriculum must be ladder or fixed');
if (!['direct', 'program', 'bindall'].includes(P.mode)) throw new Error('--mode must be direct, program or bindall');
if (!(Number.isInteger(P.k) && P.k >= 0 && P.k <= P.A)) throw new Error('--k must be a whole number from 0 (dense) to --A');
if (P.k && P.grow) throw new Error('--grow works with dense creatures only');
if (!(Number.isInteger(P.grow) && P.grow >= 0)) throw new Error('--grow must be a whole number of arms');
if (!(P.pass >= 0 && P.pass <= 1)) throw new Error('--pass must be between 0 and 1');
for (const k of ['minutes', 'H', 'A', 'n', 'seed', 'probeEvery']) if (!(P[k] > 0)) throw new Error(`--${k} must be a positive number`);
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
const SIZES = Array.from({ length: SCIENCE_LARGEST }, (_, i) => i + 1);
const MAX = P.mode === 'direct' ? 24 : PROGRAM_MAX;
const task = (f, size, r) => (size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r));
const target = (t) => (P.mode === 'program' ? programFor(t.q) : P.mode === 'bindall' ? bindAllProgramFor(t.q) : t.a);
const correct = (f, t, out) => out.length < MAX && (P.mode === 'direct' ? out : programAnswer(f, out, P.mode === 'bindall' ? questionRuns(t.q) : [])) === t.a;
// greedy answer; a sparse creature runs only its top-k arms, as in training
function answer(b, q, maxLen) {
  if (!P.k) return answerDense(b, q, maxLen);
  const n = b.cfg.n, L = B.layout(b.cfg), S = B.makeScratch(b.cfg);
  const ctx = Array.from(B.encode(`${' '.repeat(n)}\n${q}`));
  let out = '';
  for (let i = 0; i < maxLen; i++) {
    const p = forwardSparse(b, L, Uint8Array.from(ctx.slice(-n).concat([0])), n, S, P.k).p;
    let best = 0;
    for (let v = 1; v < b.cfg.V; v++) if (p[v] > p[best]) best = v;
    if (best === 0) break;
    out += B.decode([best]);
    ctx.push(best);
  }
  return out;
}

const rung = Object.fromEntries(SCIENCE.map((f) => [f, P.curriculum === 'ladder' ? 1 : 4]));
function trainSize(f, r) {
  if (P.curriculum === 'fixed') return 1 + Math.floor(r() * 4);
  return r() < 0.5 ? rung[f] : 1 + Math.floor(r() * rung[f]);
}

function batchText(r) {
  const pad = `${' '.repeat(P.n)}\n`;
  const lines = Array.from({ length: 32 }, () => { const f = SCIENCE[Math.floor(r() * SCIENCE.length)]; const t = task(f, trainSize(f, r), r); return `${pad}${t.q}${target(t)}\n`; });
  const text = lines.join('');
  const targets = [];
  let inA = false;
  for (let i = 1; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}

let brain = B.createBrain(cfg, P.seed), tr = P.k ? new SparseTrainer(brain, { lr: P.lr, k: P.k, lazy: true }) : new B.Trainer(brain, { lr: P.lr });
const growRand = B.rng(77 + P.seed), growths = [];
let stalled = 0;
const r = B.rng(5 + 1000 * (P.seed - 1));
const probeRand = B.rng(2020 + P.seed); // the probe's own questions, never the sealed test's
const climbs = [], curve = [];
let tb = batchText(r), steps = 0, trainMs = 0;
while (trainMs / 60000 < P.minutes) {
  const t1 = performance.now();
  for (let i = 0; i < 40; i++) {
    const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
    tr.step(pos.map(() => tb.tokens), pos);
    steps++;
  }
  const before = Math.floor(trainMs / (P.probeEvery * 60000));
  trainMs += performance.now() - t1; // batches and probes are not training time
  tb = batchText(r);
  if (Math.floor(trainMs / (P.probeEvery * 60000)) > before) {
    const at = {}, climbed = climbs.length;
    for (const f of SCIENCE) {
      let c = 0;
      for (let k = 0; k < P.probePer; k++) { const t = task(f, rung[f], probeRand); if (correct(f, t, answer(brain, t.q, MAX))) c++; }
      at[f] = c / P.probePer;
      if (P.curriculum === 'ladder' && at[f] >= P.pass && rung[f] < SCIENCE_LARGEST) { rung[f]++; climbs.push({ minutes: round(trainMs / 60000, 1), family: f, to: rung[f] }); }
    }
    const mean = round(SCIENCE.reduce((s, f) => s + at[f], 0) / SCIENCE.length, 3);
    stalled = climbs.length > climbed ? 0 : stalled + 1;
    const top = SCIENCE.every((f) => rung[f] === SCIENCE_LARGEST);
    if (P.grow && stalled >= 2 && !top && brain.cfg.A < P.grow) {
      const g = growBusiestArm(brain, tr, tb.tokens, tb.targets.slice(0, 400), growRand);
      brain = g.brain; tr = g.trainer; stalled = 0;
      growths.push({ minutes: round(trainMs / 60000, 1), steps, split: g.split, arms: brain.cfg.A });
    }
    curve.push({ minutes: round(trainMs / 60000, 1), steps, probeAtRung: mean, rungs: { ...rung }, arms: brain.cfg.A });
    console.log(JSON.stringify(curve.at(-1)));
  }
}

// sealed test: every family at every size 1-8, 20 questions each
const sr = B.rng(41000), bySize = {}, byTask = {};
for (const f of SCIENCE) {
  byTask[f] = {};
  for (const size of SIZES) {
    let c = 0;
    for (let k = 0; k < 20; k++) { const t = task(f, size, sr); if (correct(f, t, answer(brain, t.q, MAX))) c++; }
    byTask[f][size] = round(c / 20, 3);
    bySize[size] = (bySize[size] || 0) + c / 20 / SCIENCE.length;
  }
}
// how far up each family goes: the largest size with at least half right, with every smaller size also at least half right
const reach = Object.fromEntries(SCIENCE.map((f) => { let s = 0; while (s < SCIENCE_LARGEST && byTask[f][s + 1] >= 0.5) s++; return [f, s]; }));
const result = {
  name: `Ladder (${P.curriculum} curriculum, ${P.mode} answers, no books)`, date: new Date().toISOString(), commit: commit(),
  settings: P, params: brain.params.length, arms: brain.cfg.A, growths, steps, finalRungs: rung, climbs, curve,
  sealed: { bySize: Object.fromEntries(Object.entries(bySize).map(([s, v]) => [s, round(v, 3)])), reach, meanReach: round(SCIENCE.reduce((s, f) => s + reach[f], 0) / SCIENCE.length, 2), byTask },
  note: 'No book text: every training line is a generated science task. The probe (its own seed) moves the ladder; the sealed test (seed 41000) scores sizes 1-8 and was not used for any decision. Reach is the largest size with at least half right at it and every smaller size.',
};
// the result first, so a failure while saving weights never loses the sealed scores
console.log(`wrote ${writeResult(`ladder-${P.curriculum}-${P.mode}${a.name ? `-${a.name}` : ''}${P.grow ? `-grow${P.grow}` : ''}${P.seed > 1 ? `-seed${P.seed}` : ''}`, result)}: ${steps} steps, mean reach ${result.sealed.meanReach}, by size ${JSON.stringify(result.sealed.bySize)}`);
if (process.env.OCTOPHIN_SAVE) {
  writeFloats(`${process.env.OCTOPHIN_SAVE}.f32`, brain.params);
  fs.writeFileSync(`${process.env.OCTOPHIN_SAVE}.json`, JSON.stringify({ cfg: brain.cfg, mode: P.mode, commit: result.commit, steps }));
}
