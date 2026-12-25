// Does showing the work help? Two identical creatures practise arithmetic with precedence and table
// sums for the same training time (monotonic clock): one sees only question and answer, the other
// sees every intermediate step (world/scratchpad.js). Both are scored on the exact FINAL answer on
// one sealed test (fixed seed), at practised sizes and at larger sizes never practised.
//
//   node experiments/scratchpad.mjs [--minutes 60] [--H 256] [--A 6] [--n 64]
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { makeStructure } from '../world/structures.js';
import { WORKED, withWork } from '../world/scratchpad.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = { minutes: Number(a.minutes || 60), H: Number(a.H || 256), A: Number(a.A || 6), n: Number(a.n || 64), batch: 32, lr: 2e-3 };
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
const TRAIN = { calc: 4, sum: 3 };
const PRACTISED = { calc: [1, 2, 3, 4], sum: [1, 2, 3] };
const LONGER = { calc: [5, 6], sum: [4, 5] };

function batchText(r, worked) {
  const lines = Array.from({ length: 48 }, () => {
    const f = WORKED[Math.floor(r() * WORKED.length)], size = 1 + Math.floor(r() * TRAIN[f]);
    const t = worked ? withWork(f, size, r) : makeStructure(f, size, r);
    return `${t.q}${t.a}\n`;
  });
  const text = `${' '.repeat(P.n)}\n${lines.join('')}`;
  const targets = [];
  let inA = false;
  for (let i = P.n; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}

// the final answer is whatever follows the last '|' (or the whole reply without work)
const final = (reply) => reply.split('|').at(-1);

function sealed(brain, table, perCell) {
  const r = B.rng(5151), by = {};
  let ok = 0, n = 0;
  for (const f of WORKED) { by[f] = {}; for (const size of table[f]) { let c = 0; for (let k = 0; k < perCell; k++) { const t = makeStructure(f, size, r); if (final(answer(brain, t.q, 64)) === t.a) c++; } by[f][size] = c / perCell; ok += c; n += perCell; } }
  return { overall: round(ok / n, 3), byTask: by };
}

function run(worked) {
  const brain = B.createBrain(cfg, 1), tr = new B.Trainer(brain, { lr: P.lr }), r = B.rng(5);
  let tb = batchText(r, worked), steps = 0, ms = 0;
  const curve = [];
  while (ms / 60000 < P.minutes) {
    const t1 = performance.now();
    for (let i = 0; i < 40; i++) {
      const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
      tr.step(pos.map(() => tb.tokens), pos);
      steps++;
    }
    tb = batchText(r, worked);
    const before = Math.floor(ms / 600000);
    ms += performance.now() - t1;
    if (Math.floor(ms / 600000) > before) { // every 10 training minutes, not counted as training
      const s = sealed(brain, PRACTISED, 10);
      curve.push({ minutes: round(ms / 60000, 1), steps, practised: s.overall });
      console.log(`[${worked ? 'worked' : 'plain'}] ${curve.at(-1).minutes} min, ${steps} steps: practised ${s.overall} ${JSON.stringify(s.byTask)}`);
    }
  }
  return { steps, curve, practised: sealed(brain, PRACTISED, 40), longer: sealed(brain, LONGER, 30) };
}

const plain = run(false), worked = run(true);
const result = {
  name: 'Showing the work (scratchpads for arithmetic and table sums)', date: new Date().toISOString(), commit: commit(),
  settings: P, params: B.createBrain(cfg, 1).params.length, practisedUpTo: TRAIN, plain, worked,
  note: 'Exact-match accuracy of the final answer on one sealed test (fixed seed). Equal training time on the monotonic clock; the worked creature spends some of its steps on intermediate characters.',
};
console.log(`wrote ${writeResult('-scratchpad', result)}: plain practised ${plain.practised.overall} longer ${plain.longer.overall}; worked practised ${worked.practised.overall} longer ${worked.longer.overall}`);
