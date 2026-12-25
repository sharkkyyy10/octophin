// Overfitting check for the genome head-to-head: retrain the hand-written brain or the saved best
// genome with exactly the settings of experiments/genome.mjs, and every 90 training seconds record
// its score on training text and on exam A. Exam B is never read here.
//
//   node experiments/overfit-check.mjs --which hand|genome --from results/genome.json [--seconds 900] [--H 96]
// (--H shrinks the hand-written brain's arms, for a size-matched control: --H 8 is about 11,000 weights)
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { createGenomeBrain, GenomeTrainer, scoreAt, normalise } from '../brain/vm.js';
import { args, commit, examKey, round, writeResult } from './lib.mjs';

const a = args();
const P = { which: a.which || 'hand', seconds: Number(a.seconds || 900), every: 90, H: Number(a.H || 96) };
const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const st = stages[1];
const rand = B.rng(1 * 7 + 3);
const fitBlocks = st.train.filter((_, i) => i % 10 !== 0);
// a fixed sample of training positions to measure memorisation
const trainPos = [];
{ const r = B.rng(77); while (trainPos.length < 2000) { const [s, e] = st.train[Math.floor(r() * st.train.length)]; if (e - s > 40) trainPos.push(s + 16 + Math.floor(r() * (e - s - 20))); } }
const starts = (blocks, n, win) => { const out = []; for (let i = 0; i < n; i++) { const [s, e] = blocks[Math.floor(rand() * blocks.length)]; if (e - s > win + 20) out.push(s + 16 + Math.floor(rand() * (e - s - win - 20))); } return out; };

let score, step, params;
if (P.which === 'genome') {
  const genome = normalise(JSON.parse(fs.readFileSync(a.from, 'utf8')).best.genome);
  const brain = createGenomeBrain(genome, 99), tr = new GenomeTrainer(brain, { lr: 3e-3 });
  score = (pos) => scoreAt(brain, st.tokens, pos, 8);
  step = () => tr.step(st.tokens, starts(fitBlocks, 8, 8), 8);
  params = brain.params.length;
} else {
  const hand = B.createBrain({ ...B.DEFAULT_CFG, A: 3, H: P.H }, 99), tr = new B.Trainer(hand, { lr: 2e-3 });
  const s = C.makeSampler(stages, 1, 0, rand);
  score = (pos) => B.evaluate(hand, st.tokens, pos) / Math.LN2;
  step = () => { const [tk, ps] = s(32); tr.step(tk, ps); };
  params = hand.params.length;
}
const curve = [];
let ms = 0, steps = 0, next = P.every * 1000;
while (ms < P.seconds * 1000) {
  const t1 = performance.now();
  for (let i = 0; i < 20; i++) { step(); steps++; }
  ms += performance.now() - t1;
  if (ms >= next) { next += P.every * 1000; curve.push({ seconds: Math.round(ms / 1000), steps, train: round(score(trainPos)), examA: round(score(st.examA)) }); console.log(JSON.stringify(curve.at(-1))); }
}
const tag = P.which === 'hand' && P.H !== 96 ? `hand-H${P.H}` : P.which;
const result = { name: `Overfitting check (${tag})`, date: new Date().toISOString(), commit: commit(), examKey: examKey(), settings: P, params, curve, note: 'Bits per character on a fixed sample of training positions and on exam A; exam B is not read.' };
console.log(`wrote ${writeResult(`-overfit-${tag}`, result)}`);
