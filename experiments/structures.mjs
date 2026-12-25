// Structures: can one creature learn exact answers on symbolic and structured tasks (arithmetic
// with precedence, logic, bracket matching, folder trees, JSON paths, table sums)? It practises
// small sizes; a sealed test (fixed seed, never used for training decisions) scores the practised
// sizes and, separately, larger sizes it never saw. Time is measured on the monotonic clock, so a
// machine that sleeps does not eat the budget.
//
//   node experiments/structures.mjs [--minutes 60] [--H 256] [--A 6] [--n 64]
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { makeStructure, STRUCTURES } from '../world/structures.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = { minutes: Number(a.minutes || 60), H: Number(a.H || 256), A: Number(a.A || 6), n: Number(a.n || 64), batch: 32, lr: 2e-3, every: 5 };
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
// practised sizes keep questions inside the context window; the larger sizes test generalisation
const TRAIN = { calc: 4, bool: 4, bal: 5, tree: 2, json: 2, sum: 3 }; // tree 3 can exceed a 64-character window
const PRACTISED = { calc: [1, 2, 4], bool: [1, 2, 4], bal: [2, 3, 5], tree: [1, 2], json: [1, 2], sum: [1, 3] };
const LONGER = { calc: [6], bool: [6], bal: [7, 8], tree: [5], json: [3], sum: [5] };

function batchText(r) {
  const lines = Array.from({ length: 48 }, () => { const f = STRUCTURES[Math.floor(r() * STRUCTURES.length)]; const t = makeStructure(f, 1 + Math.floor(r() * TRAIN[f]), r); return `${t.q}${t.a}\n`; });
  const text = `${' '.repeat(P.n)}\n${lines.join('')}`;
  const targets = [];
  let inA = false;
  for (let i = P.n; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}

function sealed(brain, table, perCell) {
  const r = B.rng(4242), by = {};
  let ok = 0, n = 0;
  for (const f of STRUCTURES) { by[f] = {}; for (const size of table[f] || []) { let c = 0; for (let k = 0; k < perCell; k++) { const t = makeStructure(f, size, r); if (answer(brain, t.q, 8) === t.a) c++; } by[f][size] = c / perCell; ok += c; n += perCell; } }
  return { overall: round(ok / n, 3), byTask: by };
}

// a baseline that always gives the most common answer of each family at each size; the most
// common answer is learned from separate draws (seed 777), then scored on the sealed tasks
function majority(table, perCell) {
  const learn = B.rng(777), common = {};
  for (const f of STRUCTURES) for (const size of table[f] || []) {
    const counts = {};
    for (let k = 0; k < 400; k++) { const x = makeStructure(f, size, learn).a; counts[x] = (counts[x] || 0) + 1; }
    common[`${f}:${size}`] = Object.entries(counts).sort((x, y) => y[1] - x[1])[0][0];
  }
  const r = B.rng(4242);
  let ok = 0, n = 0;
  for (const f of STRUCTURES) for (const size of table[f] || []) for (let k = 0; k < perCell; k++) { if (makeStructure(f, size, r).a === common[`${f}:${size}`]) ok++; n++; }
  return round(ok / n, 3);
}

const brain = B.createBrain(cfg, 1), tr = new B.Trainer(brain, { lr: P.lr }), r = B.rng(5);
const curve = [];
let tb = batchText(r), steps = 0, trainMs = 0;
while (trainMs / 60000 < P.minutes) {
  const t1 = performance.now();
  for (let i = 0; i < 40; i++) {
    const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
    tr.step(pos.map(() => tb.tokens), pos);
    steps++;
  }
  tb = batchText(r);
  const before = Math.floor(trainMs / (P.every * 60000));
  trainMs += performance.now() - t1; // checkpoints below are not counted as training time
  if (Math.floor(trainMs / (P.every * 60000)) > before) {
    const s = sealed(brain, PRACTISED, 10);
    curve.push({ minutes: round(trainMs / 60000, 1), steps, practised: s.overall });
    console.log(`${curve.at(-1).minutes} min, ${steps} steps: practised ${s.overall} ${JSON.stringify(s.byTask)}`);
  }
}
const practised = sealed(brain, PRACTISED, 40), longer = sealed(brain, LONGER, 20);
const result = {
  name: 'Structures (symbolic and structured tasks)', date: new Date().toISOString(), commit: commit(),
  settings: P, params: brain.params.length, steps, practisedUpTo: TRAIN, curve, practised, longer,
  baseline: { practised: majority(PRACTISED, 40), longer: majority(LONGER, 20) },
  note: 'Exact-match accuracy on the sealed test (fixed seed). The baseline always answers the most common answer for each family and size, measured on the same sealed tasks. Questions longer than the context window cannot be read whole.',
};
console.log(`wrote ${writeResult('-structures', result)}: ${brain.params.length} parameters, practised ${practised.overall} (baseline ${result.baseline.practised}), longer ${longer.overall} (baseline ${result.baseline.longer})`);
