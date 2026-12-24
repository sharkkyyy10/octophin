// Seeds instead of weights: evolution strategies against gradient descent on one arm.
// A gradient contribution ships the arm's whole change (tens of KB). An evolution-strategies
// contribution ships a 4-byte seed and two 4-byte scores: the seed regenerates a random nudge of
// the arm exactly, the scores say how much the nudge and its mirror image helped. Summing many
// such reports rebuilds an update anyone can re-derive from the seeds. Same arm, same parent,
// same wall-clock time; both scored on the secret exam B.
//
//   node experiments/es.mjs [--seconds 180] [--pop 32] [--sigma 0.02]
import * as B from '../brain/brain.js';
import { args, commit, examKey, round, writeResult } from './lib.mjs';

const a = args();
const P = { seconds: Number(a.seconds || 180), pop: Number(a.pop || 32), sigma: Number(a.sigma || 0.02), lr: Number(a.lr || 0.01), batch: 256, arm: 0 };
const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const st = stages[1];

const parent = C.newCreature().hemis.L;
{
  const t = new B.Trainer(parent, { lr: 4e-3 });
  const s = C.makeSampler(stages, 1, 0, B.rng(1));
  for (let i = 0; i < 300; i++) { const [tk, ps] = s(32); t.step(tk, ps); }
}
const examB = (b) => round(B.evaluate(b, st.tokens, st.examB) / Math.LN2);
const before = examB(parent);

// Gradient descent on the arm only.
const sgd = B.cloneBrain(parent);
let sgdSteps = 0;
{
  const tr = new B.Trainer(sgd, { lr: 1e-3, train: { embed: false, gate: false, arms: [P.arm] } });
  const s = C.makeSampler(stages, 1, 0, B.rng(7));
  const t0 = Date.now();
  while ((Date.now() - t0) / 1000 < P.seconds) { const [tk, ps] = s(32); tr.step(tk, ps); sgdSteps++; }
}
const armBytes = B.armSlice(sgd, P.arm).length; // int8 per weight in a quantised update

// Evolution strategies with antithetic seeded nudges and rank-shaped scores.
const es = B.cloneBrain(parent);
let reports = 0, iterations = 0;
{
  const arm = B.armSlice(es, P.arm), n = arm.length;
  const s = C.makeSampler(stages, 1, 0, B.rng(9));
  const noise = (seed, out) => { const r = B.rng(seed); for (let i = 0; i < n; i += 2) { const u = Math.max(r(), 1e-12), v = r(), m = Math.sqrt(-2 * Math.log(u)); out[i] = m * Math.cos(2 * Math.PI * v); if (i + 1 < n) out[i + 1] = m * Math.sin(2 * Math.PI * v); } };
  const eps = new Float32Array(n), grad = new Float32Array(n), base = new Float32Array(n);
  const t0 = Date.now();
  let seedCounter = 1;
  while ((Date.now() - t0) / 1000 < P.seconds) {
    const [tk, ps] = s(P.batch);
    const loss = () => B.evaluate(es, tk, ps);
    base.set(arm);
    const results = [];
    for (let k = 0; k < P.pop && (Date.now() - t0) / 1000 < P.seconds; k++) {
      const seed = seedCounter++;
      noise(seed, eps);
      for (let i = 0; i < n; i++) arm[i] = base[i] + P.sigma * eps[i];
      const plus = loss();
      for (let i = 0; i < n; i++) arm[i] = base[i] - P.sigma * eps[i];
      const minus = loss();
      results.push({ seed, plus, minus }); // the whole report: 4-byte seed + two 4-byte scores
      reports++;
    }
    arm.set(base);
    if (results.length < 2) break;
    // rank all 2N scores together (centred ranks, lower loss = higher utility), then rebuild the
    // update from the seeds alone: grad = sum_i (u(plus_i) - u(minus_i)) eps_i / (N sigma)
    const all = results.flatMap((x, i) => [[x.plus, i, 1], [x.minus, i, -1]]).sort((p, q) => q[0] - p[0]);
    const util = results.map(() => 0);
    all.forEach(([, i, sign], r) => { util[i] += sign * (r / (all.length - 1) - 0.5); });
    grad.fill(0);
    results.forEach((x, i) => { noise(x.seed, eps); for (let j = 0; j < n; j++) grad[j] += util[i] * eps[j]; });
    for (let j = 0; j < n; j++) arm[j] += (P.lr / (results.length * P.sigma)) * grad[j];
    iterations++;
  }
}

const result = {
  name: 'Seeds instead of weights (evolution strategies vs gradient descent, one arm)', date: new Date().toISOString(), commit: commit(), examKey: examKey(),
  settings: P, lesson: st.name, parentExamB: before,
  gradient: { examB: examB(sgd), steps: sgdSteps, bytesPerContribution: armBytes },
  evolutionStrategies: { examB: examB(es), iterations, reports, bytesPerContribution: 12 },
  bandwidthRatio: Math.round(armBytes / 12),
  verdict: examB(es) < examB(sgd) ? 'evolution strategies learned more than gradient descent in the same time' : 'gradient descent learned more in the same time; evolution strategies cut bandwidth but learn slower at this swarm size',
};
console.log(`wrote ${writeResult('-es', result)}: parent ${before}, gradient ${result.gradient.examB}, seeds ${result.evolutionStrategies.examB} bits/char; ${result.bandwidthRatio}x less bandwidth per contribution`);
