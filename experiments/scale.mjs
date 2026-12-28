// Scale: one creature, every world. Half of each batch is book text (every lesson's training
// blocks), half is generated tasks with exact answers (self-play, structures, science), so the
// task half never runs out. Run once per size, in parallel for equal conditions:
//   node experiments/scale.mjs --name dense2m --H 1024 --A 2 --k 0      (2.30M weights, all used)
//   node experiments/scale.mjs --name sparse10m --H 1024 --A 9 --k 2    (10.34M, 2 arms per character)
//   node experiments/scale.mjs --name sparse100m --H 1024 --A 87 --k 2  (99.97M, 2 arms per character)
// All three compute 2 arms per character, so they differ only in how much they can store.
// Training time is measured on the monotonic clock. At the end the creature is scored once: exact
// answers on sealed tasks (fixed seed) per world at practised and larger sizes, and bits per
// character on every lesson's exam B.
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { forwardSparse, SparseTrainer, evaluateSparse } from '../brain/sparse.js';
import { makeTask } from '../world/selfplay.js';
import { makeStructure } from '../world/structures.js';
import { makeScience, SCIENCE } from '../world/science.js';
import { args, commit, examKey, round, writeResult } from './lib.mjs';

const a = args();
const P = { name: a.name || 'scale', minutes: Number(a.minutes || 240), H: Number(a.H || 1024), A: Number(a.A || 2), k: Number(a.k || 0), n: 64, batch: 32, lr: 1e-3, every: 30 };
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
const C = await import('../ci/common.mjs');
const books = C.loadStages().filter((s) => !s.warmup);

const WORLDS = {
  selfplay: { make: makeTask, practised: { count: [2, 4, 6], sort: [2, 3, 4], reverse: [2, 3, 4], add: [1, 2] }, larger: { count: [10], sort: [6], reverse: [6], add: [3, 4] } },
  structures: { make: makeStructure, practised: { calc: [1, 2, 3], bool: [1, 2, 3], bal: [2, 3, 4], tree: [1, 2], json: [1, 2], sum: [1, 2] }, larger: { calc: [5], bool: [5], bal: [6], tree: [3], json: [3], sum: [4] } },
  science: { make: makeScience, practised: Object.fromEntries(SCIENCE.map((f) => [f, [1, 2, 3]])), larger: Object.fromEntries(SCIENCE.map((f) => [f, [4]])) },
};
const TASKS = [];
for (const [w, W] of Object.entries(WORLDS)) for (const [f, sizes] of Object.entries(W.practised)) TASKS.push({ w, f, max: Math.max(...sizes) });

function taskText(r) {
  const lines = Array.from({ length: 48 }, () => { const t = TASKS[Math.floor(r() * TASKS.length)]; const x = WORLDS[t.w].make(t.f, 1 + Math.floor(r() * t.max), r); return `${x.q}${x.a}\n`; });
  const text = `${' '.repeat(P.n)}\n${lines.join('')}`;
  const targets = [];
  let inA = false;
  for (let i = P.n; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}
function textPos(r) {
  const st = books[Math.floor(r() * books.length)];
  for (;;) { const [s, e] = st.train[Math.floor(r() * st.train.length)]; if (e - s > P.n + 2) return [st.tokens, s + P.n + Math.floor(r() * (e - s - P.n))]; }
}

function answer(brain, q, maxLen = 16) {
  const n = brain.cfg.n, L = B.layout(brain.cfg), S = B.makeScratch(brain.cfg);
  const ctx = Array.from(B.encode(`${' '.repeat(n)}\n${q}`));
  let out = '';
  for (let i = 0; i < maxLen; i++) {
    const buf = Uint8Array.from(ctx.slice(-n).concat([0]));
    const p = P.k ? forwardSparse(brain, L, buf, n, S, P.k).p : B.forwardInto(brain, L, buf, n, S);
    let best = 0;
    for (let v = 1; v < brain.cfg.V; v++) if (p[v] > p[best]) best = v;
    if (best === 0) break;
    out += B.decode([best]);
    ctx.push(best);
  }
  return out;
}
function sealed(brain, which, perCell) {
  const out = {};
  for (const [w, W] of Object.entries(WORLDS)) {
    const r = B.rng(31337), by = {};
    let ok = 0, n = 0;
    for (const [f, sizes] of Object.entries(W[which])) { by[f] = {}; for (const size of sizes) { let c = 0; for (let k = 0; k < perCell; k++) { const t = W.make(f, size, r); if (answer(brain, t.q) === t.a) c++; } by[f][size] = round(c / perCell, 3); ok += c; n += perCell; } }
    out[w] = { overall: round(ok / n, 3), byTask: by };
  }
  return out;
}

const brain = B.createBrain(cfg, 1), r = B.rng(5);
const tr = P.k ? new SparseTrainer(brain, { lr: P.lr, k: P.k, lazy: true }) : new B.Trainer(brain, { lr: P.lr });
let tb = taskText(r), steps = 0, ms = 0;
const curve = [];
console.log(`${P.name}: ${brain.params.length} weights`);
while (ms / 60000 < P.minutes) {
  const t1 = performance.now();
  for (let i = 0; i < 20; i++) {
    const toks = [], pos = [];
    for (let j = 0; j < P.batch; j++) {
      if (j % 2 === 0) { toks.push(tb.tokens); pos.push(tb.targets[Math.floor(r() * tb.targets.length)]); }
      else { const [t, p] = textPos(r); toks.push(t); pos.push(p); }
    }
    tr.step(toks, pos);
    steps++;
  }
  tb = taskText(r);
  const before = Math.floor(ms / (P.every * 60000));
  ms += performance.now() - t1;
  if (Math.floor(ms / (P.every * 60000)) > before) {
    const s = sealed(brain, 'practised', 5); // a small look; not used for any decision
    curve.push({ minutes: round(ms / 60000, 1), steps, selfplay: s.selfplay.overall, structures: s.structures.overall, science: s.science.overall });
    console.log(JSON.stringify(curve.at(-1)));
  }
}
const evalText = (pos, st) => (P.k ? evaluateSparse(brain, st.tokens, pos, P.k) : B.evaluate(brain, st.tokens, pos)) / Math.LN2;
const result = {
  name: `Scale: one creature, every world (${P.name})`, date: new Date().toISOString(), commit: commit(), examKey: examKey(),
  settings: P, params: brain.params.length, steps, curve,
  practised: sealed(brain, 'practised', 20), larger: sealed(brain, 'larger', 20),
  examB: Object.fromEntries(books.map((st) => [st.name, round(evalText(st.examB, st))])),
  note: 'Half of every batch is book text, half generated tasks. Exact-match accuracy on sealed tasks (fixed seed, 20 per family and size); bits per character on each lesson\'s exam B, read once at the end.',
};
console.log(`wrote ${writeResult(`-scale-${P.name}`, result)}: practised ${JSON.stringify(Object.fromEntries(Object.entries(result.practised).map(([w, x]) => [w, x.overall])))} examB ${JSON.stringify(result.examB)}`);
