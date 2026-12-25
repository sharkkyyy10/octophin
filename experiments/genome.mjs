// The evolved genome experiment. A MAP-Elites archive of genomes (cells: program length x
// loops x fast memory) evolves by structural mutation and crossover; each candidate is trained
// from scratch for a few seconds and judged on a validation slice of TRAINING blocks (no exam is
// ever used to steer evolution). Then the best genome and the hand-written brain are each trained
// from scratch for the same time and scored on the secret exam B: does a self-invented
// architecture beat the designed one at equal training time? (The search itself is not counted, and
// the two keep their own learning rates and batches.) Time is measured on the monotonic clock, so a
// machine that sleeps does not consume the budget.
//
//   node experiments/genome.mjs --quick
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { createGenomeBrain, GenomeTrainer, evaluateGenome, scoreAt, seedGenome, schedule, OPS } from '../brain/vm.js';
import { mutate, crossover, Archive, cellOf } from '../brain/genome-evolve.js';
import { args, commit, examKey, round, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = { candidates: quick ? 60 : 400, candidateSeconds: quick ? 4 : 20, finalSeconds: quick ? 90 : 900, D: 32, seed: 1 };
const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const st = stages[1];
const rand = B.rng(P.seed * 7 + 3);

// Validation: every tenth training block (still training text, never an exam).
const valBlocks = st.train.filter((_, i) => i % 10 === 0), fitBlocks = st.train.filter((_, i) => i % 10 !== 0);
const starts = (blocks, n, win) => {
  const out = [];
  for (let i = 0; i < n; i++) { const [s, e] = blocks[Math.floor(rand() * blocks.length)]; if (e - s > win + 20) out.push(s + 16 + Math.floor(rand() * (e - s - win - 20))); }
  return out;
};
const valStarts = starts(valBlocks, 120, 8);

function trainGenome(genome, seconds, seed) {
  const brain = createGenomeBrain(genome, seed);
  const tr = new GenomeTrainer(brain, { lr: 3e-3 });
  const t0 = performance.now();
  let steps = 0;
  while ((performance.now() - t0) / 1000 < seconds) { tr.step(st.tokens, starts(fitBlocks, 8, 8), 8); steps++; }
  return { brain, steps };
}

const archive = new Archive();
const t0 = Date.now();
for (let c = 0; c < P.candidates; c++) {
  let g;
  if (c === 0 || archive.elites().length === 0) g = seedGenome(P.D);
  else {
    const p1 = archive.sample(rand), p2 = archive.sample(rand);
    g = p2 && rand() < 0.3 ? crossover(p1.genome, p2.genome, rand) : mutate(p1.genome, rand);
  }
  const { brain, steps } = trainGenome(g, P.candidateSeconds, c + 1);
  const fit = round(evaluateGenome(brain, st.tokens, valStarts, 8));
  if (Number.isFinite(fit)) archive.offer(g, fit, { steps, ops: g.prog.length, depth: schedule(g.prog).length });
  if ((c + 1) % 10 === 0 && archive.best()) console.log(`candidate ${c + 1}: best validation ${archive.best().fitness} bits/char across ${archive.elites().length} cells`);
}

const best = archive.best();
if (!best) throw new Error('no candidate produced a finite validation score');
console.log(`training the best genome and the hand-written brain for ${P.finalSeconds} s each`);
const g = trainGenome(best.genome, P.finalSeconds, 99);
const genomeExamB = round(scoreAt(g.brain, st.tokens, st.examB, 8));
const hand = B.createBrain({ ...B.DEFAULT_CFG, A: 3 }, 99);
let handSteps = 0;
{
  const tr = new B.Trainer(hand, { lr: 2e-3 });
  const s = C.makeSampler(stages, 1, 0, rand);
  const t1 = performance.now();
  while ((performance.now() - t1) / 1000 < P.finalSeconds) { const [tk, ps] = s(32); tr.step(tk, ps); handSteps++; }
}
const handExamB = round(B.evaluate(hand, st.tokens, st.examB) / Math.LN2);
const opName = Object.fromEntries(Object.entries(OPS).map(([k, v]) => [v, k]));
const result = {
  name: 'Evolved genome', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(), examKey: examKey(),
  settings: P, lesson: st.name, seconds: Math.round((Date.now() - t0) / 1000),
  archive: archive.elites().map((e) => ({ cell: cellOf(e.genome), validation: e.fitness, ops: e.ops, depth: e.depth })).sort((x, y) => x.validation - y.validation),
  best: { cell: cellOf(best.genome), validation: best.fitness, program: best.genome.prog.map((x) => [opName[x[0]], ...x.slice(1)]), params: g.brain.params.length, depth: schedule(best.genome.prog).length, genome: best.genome },
  headToHead: { genomeExamB, handExamB, handParams: hand.params.length, genomeParams: g.brain.params.length, seconds: P.finalSeconds, genomeSteps: g.steps, handSteps, clock: 'monotonic' },
  verdict: genomeExamB < handExamB ? 'the evolved genome beat the hand-written brain at equal training time (search not counted)' : 'the hand-written brain is still ahead at equal training time',
};
console.log(`wrote ${writeResult('-genome', result)}: ${result.verdict} (${genomeExamB} vs ${handExamB} bits/char on exam B)`);
