// Phase 3 experiment: curiosity. Two creatures from the same parent and the same compute learn
// the four books. Twin (control): the fixed curriculum, books in order, equal chunks.
// Curious: after every chunk it probes the chunk's book on part of exam A, and picks the next
// book by learning progress (epsilon-greedy, epsilon 0.1). Probes are charged as compute.
// Gate: the curious creature reaches the twin's final mean exam B with at most 70% of the
// twin's compute.
//
//   node experiments/phase3.mjs --quick
import * as B from '../brain/brain.js';
import { chooseLesson } from '../ci/curiosity.mjs';
import { args, commit, examKey, round, updateGate, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = {
  chunk: quick ? 200 : 1000, chunksPerBook: quick ? 10 : 40, batch: 32, lr: 2e-3,
  probePositions: 300, reportPositions: quick ? 500 : 2000, k: 3, epsilon: 0.1, seed: 1,
};
// A forward pass is about a third of a training step; a probe of N positions costs N / batch / 3 steps.
P.probeCost = Math.ceil(P.probePositions / P.batch / 3);

const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const books = stages.map((s, i) => i).filter((i) => !stages[i].warmup);
const total = P.chunk * P.chunksPerBook * books.length;
const reportB = () => (brain) => round(books.reduce((t, j) => t + B.evaluate(brain, stages[j].tokens, stages[j].examB.slice(0, P.reportPositions)) / Math.LN2, 0) / books.length);
const meanB = reportB();

function trainChunk(trainer, j, rand) {
  const sampler = C.makeSampler(stages, j, 0, rand);
  for (let i = 0; i < P.chunk; i++) { const [tk, ps] = sampler(P.batch); trainer.step(tk, ps); }
}

function twin() {
  const rand = B.rng(P.seed * 13 + 1);
  const brain = C.newCreature().hemis.L;
  const tr = new B.Trainer(brain, { lr: P.lr });
  const curve = [];
  let spent = 0;
  for (const j of books) for (let c = 0; c < P.chunksPerBook; c++) {
    trainChunk(tr, j, rand); spent += P.chunk;
    curve.push({ compute: spent, meanB: meanB(brain) });
  }
  return { curve, final: curve.at(-1).meanB };
}

function curious(target) {
  const rand = B.rng(P.seed * 13 + 1);
  const brain = C.newCreature().hemis.L;
  const tr = new B.Trainer(brain, { lr: P.lr });
  const hist = books.map(() => []);
  const picks = books.map(() => 0);
  const curve = [];
  let spent = 0, reached = null;
  const probe = (i) => { spent += P.probeCost; return B.evaluate(brain, stages[books[i]].tokens, stages[books[i]].examA.slice(0, P.probePositions)); };
  books.forEach((_, i) => hist[i].push(probe(i)));
  while (spent + P.chunk <= total) {
    const i = chooseLesson(hist, { k: P.k, epsilon: P.epsilon, rand });
    trainChunk(tr, books[i], rand); spent += P.chunk; picks[i]++;
    hist[i].push(probe(i));
    const m = meanB(brain);
    curve.push({ compute: spent, book: stages[books[i]].name, meanB: m });
    if (reached === null && m <= target) reached = spent;
  }
  return { curve, final: curve.at(-1).meanB, reached, picks: Object.fromEntries(books.map((j, i) => [stages[j].name, picks[i]])) };
}

const t0 = Date.now();
const fixed = twin();
const cur = curious(fixed.final);
const ratio = cur.reached === null ? null : round(cur.reached / total, 3);
const pass = ratio !== null && ratio <= 0.7;
const result = {
  phase: 3, name: 'Curiosity', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(), examKey: examKey(),
  settings: { ...P, totalCompute: total }, seconds: Math.round((Date.now() - t0) / 1000),
  control: { arm: 'fixed curriculum twin', finalMeanB: fixed.final, curve: fixed.curve },
  treatment: { arm: 'learning-progress curriculum', finalMeanB: cur.final, computeToReachTwin: cur.reached, picks: cur.picks, curve: cur.curve },
  gate: { computeRatio: ratio, threshold: 0.7, status: pass ? 'pass' : 'fail' },
  note: 'Compute in training steps of 32 examples; probes charged at a third of a step per 32 positions. Mean exam B over the four books, bits per character.',
};
console.log(`wrote ${writeResult(3, result)}`);
updateGate(3, ratio === null ? `never reached the twin's ${fixed.final} bits/char (${result.run} run)` : `${(ratio * 100).toFixed(0)}% of the twin's compute (${result.run} run)`, result.gate.status);
console.log('gate 3:', result.gate.status, JSON.stringify(result.gate));
