// Ten million parameters at the cost of 1.25 million: a sparse creature with 16 arms of 1024
// hidden units uses only its top 2 arms per character (brain/sparse.js), against a dense creature
// that is exactly those 2 arms, so both compute the same arms per character (the sparse step still
// costs about 1.6x more, because Adam updates all of its weights). Both practise the
// self-play tasks for the same training time (monotonic clock: a sleeping machine does not count)
// and are scored on the same sealed test (fixed seed) at practised and longer lengths.
//
//   node experiments/sparse10m.mjs [--minutes 180] [--H 1024] [--A 16] [--k 2]
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { forwardSparse, SparseTrainer } from '../brain/sparse.js';
import { makeTask, line } from '../world/selfplay.js';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = { minutes: Number(a.minutes || 180), H: Number(a.H || 1024), A: Number(a.A || 16), k: Number(a.k || 2), n: 32, batch: 32, lr: 2e-3 };
const TRAIN = { count: 8, sort: 6, reverse: 6, add: 3 };
const FAM = Object.keys(TRAIN);
const PRACTISED = { count: [2, 4, 6, 8], sort: [2, 3, 4, 6], reverse: [2, 3, 4, 6], add: [1, 2, 3] };
const LONGER = { count: [12, 16], sort: [9], reverse: [9], add: [4, 5] };

function batchText(r) {
  const lines = Array.from({ length: 64 }, () => { const f = FAM[Math.floor(r() * FAM.length)]; return line(makeTask(f, 1 + Math.floor(r() * TRAIN[f]), r)); });
  const text = `${' '.repeat(P.n)}\n${lines.join('')}`;
  const targets = [];
  let inA = false;
  for (let i = P.n; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}

// greedy answer, using the same forward pass the creature trained with
function answer(brain, k, q, maxLen = 24) {
  const n = brain.cfg.n, L = B.layout(brain.cfg), S = B.makeScratch(brain.cfg);
  const ctx = Array.from(B.encode(`${' '.repeat(n)}\n${q}`));
  let out = '';
  for (let i = 0; i < maxLen; i++) {
    const buf = Uint8Array.from(ctx.slice(-n).concat([0]));
    const p = k ? forwardSparse(brain, L, buf, n, S, k).p : B.forwardInto(brain, L, buf, n, S);
    let best = 0;
    for (let v = 1; v < brain.cfg.V; v++) if (p[v] > p[best]) best = v;
    if (best === 0) break;
    out += B.decode([best]);
    ctx.push(best);
  }
  return out;
}

function sealed(brain, k, table, perCell) {
  const r = B.rng(999), by = {};
  let ok = 0, n = 0;
  for (const f of FAM) { by[f] = {}; for (const len of table[f] || []) { let c = 0; for (let j = 0; j < perCell; j++) { const t = makeTask(f, len, r); if (answer(brain, k, t.q) === t.a) c++; } by[f][len] = c / perCell; ok += c; n += perCell; } }
  return { overall: round(ok / n, 3), byTask: by };
}

function run(label, cfg, k) {
  const brain = B.createBrain(cfg, 1), r = B.rng(5);
  const tr = k ? new SparseTrainer(brain, { lr: P.lr, k }) : new B.Trainer(brain, { lr: P.lr });
  let tb = batchText(r), steps = 0, ms = 0;
  const curve = [];
  while (ms / 60000 < P.minutes) {
    const t1 = performance.now();
    for (let i = 0; i < 20; i++) {
      const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
      tr.step(pos.map(() => tb.tokens), pos);
      steps++;
    }
    tb = batchText(r);
    const before = Math.floor(ms / 1800000);
    ms += performance.now() - t1;
    if (Math.floor(ms / 1800000) > before) { // every 30 training minutes, not counted as training
      const s = sealed(brain, k, PRACTISED, 10);
      curve.push({ minutes: round(ms / 60000, 1), steps, practised: s.overall });
      console.log(`[${label}] ${curve.at(-1).minutes} min, ${steps} steps: practised ${s.overall}`);
    }
  }
  return { params: brain.params.length, steps, curve, practised: sealed(brain, k, PRACTISED, 50), longer: sealed(brain, k, LONGER, 20) };
}

const base = { ...B.DEFAULT_CFG, n: P.n, H: P.H };
const sparse = run('sparse', { ...base, A: P.A }, P.k);
const dense = run('dense', { ...base, A: P.k }, 0);
const result = {
  name: 'Ten million parameters at the cost of 1.25 million (sparse top-k against dense)', date: new Date().toISOString(), commit: commit(),
  settings: P, practisedUpTo: TRAIN, sparse, dense,
  note: 'The dense creature has exactly as many arms as the sparse one uses per character; a sparse step still costs about 1.6x more (Adam updates every weight), so the comparison is at equal training time on the monotonic clock, with step counts reported. Exact-match accuracy on the sealed test (fixed seed).',
};
console.log(`wrote ${writeResult('-sparse10m', result)}: sparse ${sparse.params} params practised ${sparse.practised.overall} longer ${sparse.longer.overall}; dense ${dense.params} params practised ${dense.practised.overall} longer ${dense.longer.overall}`);
