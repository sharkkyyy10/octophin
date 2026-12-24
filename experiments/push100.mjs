// The 100% push: how close can one creature get to perfect answers on the self-play tasks at the
// lengths it practises? A larger brain trains longer on the practised lengths; every few minutes
// it is scored on the sealed test (fixed seed, never used for training decisions) and it stops
// early at 100%. Longer-than-practised lengths are a different question and are reported apart.
//
//   node experiments/push100.mjs [--minutes 25] [--H 192] [--A 4]
import * as B from '../brain/brain.js';
import { makeTask, line } from '../world/selfplay.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = { minutes: Number(a.minutes || 25), H: Number(a.H || 192), A: Number(a.A || 4), n: 32, batch: 32, lr: 2e-3, every: 3 };
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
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

function sealed(brain, table, perCell = 20) {
  const r = B.rng(999), by = {};
  let ok = 0, n = 0;
  for (const f of FAM) { by[f] = {}; for (const len of table[f] || []) { let c = 0; for (let k = 0; k < perCell; k++) { const t = makeTask(f, len, r); if (answer(brain, t.q, 24) === t.a) c++; } by[f][len] = c / perCell; ok += c; n += perCell; } }
  return { overall: round(ok / n, 3), byTask: by };
}

const brain = B.createBrain(cfg, 1), tr = new B.Trainer(brain, { lr: P.lr }), r = B.rng(5);
const curve = [];
let tb = batchText(r), steps = 0, last = Date.now();
const t0 = Date.now();
while ((Date.now() - t0) / 60000 < P.minutes) {
  if (steps % 40 === 0) tb = batchText(r);
  const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
  tr.step(pos.map(() => tb.tokens), pos);
  steps++;
  if ((Date.now() - last) / 60000 >= P.every) {
    last = Date.now();
    const s = sealed(brain, PRACTISED);
    curve.push({ minutes: round((Date.now() - t0) / 60000, 1), steps, practised: s.overall });
    console.log(`${curve.at(-1).minutes} min, ${steps} steps: practised lengths ${s.overall} ${JSON.stringify(s.byTask)}`);
    if (s.overall >= 1) break;
  }
}
const practised = sealed(brain, PRACTISED, 50), longer = sealed(brain, LONGER, 20);
const result = {
  name: 'The 100% push (self-play tasks at practised lengths)', date: new Date().toISOString(), commit: commit(),
  settings: P, params: brain.params.length, steps, practisedUpTo: TRAIN, curve, practised, longer,
  note: 'Exact-match accuracy on the sealed test (fixed seed): 50 tasks per family and length at practised lengths, 20 at longer lengths.',
};
console.log(`wrote ${writeResult('-push100', result)}: ${brain.params.length} parameters, practised ${practised.overall}, longer ${longer.overall}`);
