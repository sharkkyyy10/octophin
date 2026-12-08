// Phase 1 experiment: never forget.
// Two creatures from the same parent and the same compute learn all five lessons in order.
//   v0 (control): replay of earlier lessons while learning + a sleep after every lesson.
//   v1: the same, plus the hippocampus (episodic store mixed through a gate) and weight
//       protection (quadratic penalty with a diagonal Fisher estimate). The Fisher estimate's
//       cost is taken out of v1's training steps, so both get the same compute.
// The protection strength is chosen on exam A (decisions); every reported number is exam B.
// Gate: after all lessons, every earlier examined lesson's exam B is within 5% of its best
// ever, and v1 forgets less than v0 on every earlier examined lesson.
//
//   node experiments/phase1.mjs --quick      (minutes; the build's first run)
//   node experiments/phase1.mjs              (full weekly run)
import * as B from '../brain/brain.js';
import { Hippocampus, evaluateWithMemory, fisherDiagonal, ProtectedTrainer } from '../brain/hippocampus.js';
import { args, commit, examKey, round, updateGate, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = {
  stepsPerLesson: Number(a.steps || (quick ? 1500 : 25_000)),
  sleepSteps: Number(a.sleep || (quick ? 300 : 5_000)),
  fisherSamples: quick ? 256 : 1024,
  batch: 32,
  lr: 2e-3,
  replayFrac: Number(a.replay || 0.3),
  lambdas: quick ? [30, 300] : [10, 100, 1000],
  evalPositions: quick ? 600 : 2000,
  seed: Number(a.seed || 1),
};

const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const examined = stages.map((s, i) => i).filter((i) => !stages[i].warmup);
const exams = stages.map((s) => ({ A: s.examA.slice(0, P.evalPositions), B: s.examB.slice(0, P.evalPositions) }));

function trainPositions(st, n, rand) {
  const out = [];
  const lens = st.train.map(([s, e]) => Math.max(0, e - s - C.N_CTX)), total = lens.reduce((x, y) => x + y, 0);
  for (let i = 0; i < n; i++) {
    let k = Math.floor(rand() * total);
    for (let j = 0; j < st.train.length; j++) { if (k < lens[j]) { out.push(st.train[j][0] + C.N_CTX + k); break; } k -= lens[j]; }
  }
  return out;
}

// Runs one arm through the whole curriculum; returns exam scores after every lesson.
function runArm(arm, lambda) {
  const rand = B.rng(P.seed * 7919 + 17);
  const brain = C.newCreature().hemis.L;
  const memory = arm === 'v1' ? new Hippocampus() : null;
  const trainer = arm === 'v1' ? new ProtectedTrainer(brain, { lr: P.lr, lambda }) : new B.Trainer(brain, { lr: P.lr });
  const fisherCost = arm === 'v1' ? Math.ceil(P.fisherSamples / P.batch) : 0;
  const after = []; // after[s] = { A: [...per lesson], B: [...] }
  let steps = 0;
  for (let s = 0; s < stages.length; s++) {
    const sampler = C.makeSampler(stages, s, P.replayFrac, rand);
    const budget = P.stepsPerLesson - (s > 0 ? fisherCost : 0);
    for (let i = 0; i < budget; i++) {
      const [tk, ps] = sampler(P.batch);
      trainer.step(tk, ps);
      if (memory) for (let j = 0; j < ps.length; j++) memory.remember(stages.findIndex((x) => x.tokens === tk[j]), tk[j], ps[j]);
      steps++;
    }
    // Sleep: replay every lesson so far, distilling from a copy of the awake brain.
    const teacher = B.cloneBrain(brain);
    const dream = C.uniformSampler(stages, s, rand);
    const sleeper = arm === 'v1' ? trainer : new B.Trainer(brain, { lr: P.lr });
    for (let i = 0; i < P.sleepSteps; i++) { const [tk, ps] = dream(P.batch); sleeper.step(tk, ps, { teacher, alpha: 0.5 }); steps++; }
    if (memory) {
      const fit = [];
      for (let j = 0; j <= s; j++) for (const p of trainPositions(stages[j], 300, rand)) fit.push([stages[j].tokens, p]);
      memory.fitGate(brain, fit);
      if (s < stages.length - 1) {
        const fs = trainPositions(stages[s], P.fisherSamples, rand).map((p) => [stages[s].tokens, p]);
        trainer.protect(fisherDiagonal(brain, fs));
      }
    }
    const score = (exam) => stages.map((st, j) => (j <= s ? round(evaluateWithMemory(brain, memory, st.tokens, exams[j][exam])) : null));
    after.push({ A: score('A'), B: score('B') });
    console.log(`[${arm}${lambda ? ` lambda=${lambda}` : ''}] after ${stages[s].name}: B ${after[s].B.filter((x) => x !== null).join(' ')}`);
  }
  return { after, steps, memoryEntries: memory ? [...memory.lessons.values()].reduce((t, x) => t + x.size, 0) : 0 };
}

// Forgetting of lesson j: final score minus its best score at any time after it was learned.
function forgetting(run, exam) {
  const last = run.after.length - 1;
  const out = {};
  for (const j of examined) {
    if (j === last) continue;
    let best = Infinity;
    for (let t = j; t <= last; t++) best = Math.min(best, run.after[t][exam][j]);
    const final = run.after[last][exam][j];
    out[stages[j].name] = { best: round(best), final: round(final), forgot: round(final - best), ratio: round(final / best) };
  }
  return out;
}

const t0 = Date.now();
const v0 = runArm('v0', 0);
const sweep = [];
let v1 = null, chosen = null;
for (const lambda of P.lambdas) {
  const run = runArm('v1', lambda);
  const fA = Object.values(forgetting(run, 'A')).reduce((t, x) => t + x.forgot, 0);
  sweep.push({ lambda, forgettingOnExamA: round(fA) });
  if (!v1 || fA < sweep.find((x) => x.lambda === chosen).forgettingOnExamA) { v1 = run; chosen = lambda; }
}
const f0 = forgetting(v0, 'B'), f1 = forgetting(v1, 'B');
const names = Object.keys(f1);
const within = Object.fromEntries(names.map((n) => [n, f1[n].ratio <= 1.05]));
const lessForgetting = Object.fromEntries(names.map((n) => [n, f1[n].forgot < f0[n].forgot]));
const pass = names.every((n) => within[n] && lessForgetting[n]);
const worst = Math.max(...names.map((n) => f1[n].ratio));
const worst0 = Math.max(...names.map((n) => f0[n].ratio));
const result = {
  phase: 1, name: 'Never forget', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(), examKey: examKey(),
  settings: P, chosenLambda: chosen, lambdaSweep: sweep, seconds: Math.round((Date.now() - t0) / 1000),
  control: { arm: 'v0', steps: v0.steps, afterEachLesson: v0.after, forgettingExamB: f0 },
  treatment: { arm: 'v1', steps: v1.steps, memoryEntries: v1.memoryEntries, afterEachLesson: v1.after, forgettingExamB: f1 },
  gate: { withinFivePercent: within, v1ForgetsLess: lessForgetting, worstRatioV1: round(worst), worstRatioV0: round(worst0), status: pass ? 'pass' : 'fail' },
  note: 'Exam B bits per character; ratio = final / best ever after the lesson was learned. Earlier examined lessons exclude the warm-up and the last lesson.',
};
console.log(`wrote ${writeResult(1, result)}`);
updateGate(1, `v1 worst ${((worst - 1) * 100).toFixed(1)}% above best (v0 ${((worst0 - 1) * 100).toFixed(1)}%), ${result.run} run`, result.gate.status);
console.log(`gate 1: ${result.gate.status}`, JSON.stringify(result.gate));
