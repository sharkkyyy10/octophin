// One mind, many worlds: does learning one thing help with another? A generalist creature learns
// language (Alice) and algorithmic tasks (self-play: counting, sorting, reversal, addition) mixed
// together for T seconds; two specialists each get the full T seconds on one world alone. Same
// architecture throughout. Language is scored on the secret exam B, tasks on the sealed test.
// If the generalist matches the specialists with half the exposure to each world, learning one
// is helping the other: transfer, the start of generality.
//
//   node experiments/generalist.mjs [--seconds 240]
import * as B from '../brain/brain.js';
import { makeTask, line } from '../world/selfplay.js';
import { answer } from './selfplay.mjs';
import { args, commit, examKey, round, writeResult } from './lib.mjs';

const a = args();
const P = { seconds: Number(a.seconds || 240), n: 32, batch: 32, lr: 3e-3 };
const cfg = { ...B.DEFAULT_CFG, n: P.n, A: 3 };
const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const st = stages[1];
const TRAIN = { count: 8, sort: 6, reverse: 6, add: 3 };
const FAM = Object.keys(TRAIN);
const SEALED = { count: [2, 4, 6, 8], sort: [2, 3, 4, 6], reverse: [2, 3, 4, 6], add: [1, 2, 3] };

// Text batches come from the training blocks (n = 32 context, so positions need 32 characters).
const textPositions = [];
for (const [s, e] of st.train) for (let p = s + P.n; p < e; p += 3) textPositions.push(p);
function taskBatch(r) {
  const lines = Array.from({ length: 64 }, () => { const f = FAM[Math.floor(r() * FAM.length)]; return line(makeTask(f, 1 + Math.floor(r() * TRAIN[f]), r)); });
  const text = `${' '.repeat(P.n)}\n${lines.join('')}`;
  const targets = [];
  let inA = false;
  for (let i = P.n; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}

function train(mix, seed) {
  const brain = B.createBrain(cfg, seed), tr = new B.Trainer(brain, { lr: P.lr }), r = B.rng(seed * 7 + 1);
  let tb = taskBatch(r), k = 0, textSteps = 0, taskSteps = 0;
  const t0 = Date.now();
  while ((Date.now() - t0) / 1000 < P.seconds) {
    if (r() < mix) { // text step
      const pos = Array.from({ length: P.batch }, () => textPositions[Math.floor(r() * textPositions.length)]);
      tr.step(pos.map(() => st.tokens), pos); textSteps++;
    } else {
      if (++k % 40 === 0) tb = taskBatch(r);
      const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
      tr.step(pos.map(() => tb.tokens), pos); taskSteps++;
    }
  }
  return { brain, textSteps, taskSteps };
}

function score(brain) {
  const text = round(B.evaluate(brain, st.tokens, st.examB) / Math.LN2);
  const r = B.rng(999);
  let ok = 0, n = 0;
  for (const f of FAM) for (const len of SEALED[f]) for (let k = 0; k < 10; k++) { const t = makeTask(f, len, r); if (answer(brain, t.q, 16) === t.a) ok++; n++; }
  return { examB: text, tasks: round(ok / n, 3) };
}

const t0 = Date.now();
const textOnly = train(1, 11), tasksOnly = train(0, 11), both = train(0.5, 11);
const s = { textOnly: score(textOnly.brain), tasksOnly: score(tasksOnly.brain), generalist: score(both.brain) };
const result = {
  name: 'One mind, many worlds (generalist vs specialists)', date: new Date().toISOString(), commit: commit(), examKey: examKey(),
  settings: P, lesson: st.name, practisedUpTo: TRAIN, sealedTest: SEALED, seconds: Math.round((Date.now() - t0) / 1000),
  textSpecialist: { ...s.textOnly, steps: textOnly.textSteps },
  taskSpecialist: { ...s.tasksOnly, steps: tasksOnly.taskSteps },
  generalist: { ...s.generalist, textSteps: both.textSteps, taskSteps: both.taskSteps },
  transfer: {
    // what the generalist keeps of each specialist's skill with about half the exposure (1 = all of it)
    language: round((s.textOnly.examB - 0) === 0 ? 0 : (8 - s.generalist.examB) / (8 - s.textOnly.examB), 3),
    tasks: s.tasksOnly.tasks > 0 ? round(s.generalist.tasks / s.tasksOnly.tasks, 3) : null,
  },
  note: 'Language is bits per character on exam B (lower is better); tasks are exact-match accuracy on the sealed test at practised lengths. Transfer for language compares improvement over an 8 bits-per-character baseline.',
};
console.log(`wrote ${writeResult('-generalist', result)}: text ${s.textOnly.examB} vs generalist ${s.generalist.examB} bits/char; tasks ${s.tasksOnly.tasks} vs generalist ${s.generalist.tasks}`);
