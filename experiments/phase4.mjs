// Phase 4 experiment: learning to learn. A lineage evolves for 50 generations. In every
// generation each candidate learns fresh synthetic languages (backprop plus its per-arm
// plasticity rule) and the fastest learner becomes the parent; its trained weights become the
// next generation's starting weights (so both arms get ordinary transfer).
//   treatment: rule parameters (eta, A, B, C, D) mutate;
//   frozen-rule control: the same lineage and training, but rule parameters never mutate.
// Measured on held-out languages never used in evolution: steps to learn at generation 1 and
// at generation 50. Gate: the treatment's steps fall by at least half, and by at least 25
// percentage points more than the control's.
//
//   node experiments/phase4.mjs --quick
import { rng } from '../brain/brain.js';
import { learnTask, markovTask, mutateRule, NEUTRAL_RULE } from '../brain/plastic.js';
import { args, commit, round, updateGate, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = {
  generations: 50, children: quick ? 3 : 7, tasksPerGeneration: quick ? 2 : 4, heldOut: quick ? 4 : 10,
  maxSteps: 1000, sigma: 0.15, seed: 1, trainTaskSeeds: 10_000, heldTaskSeeds: 900_000,
};

function measure(rules, init) {
  let t = 0;
  for (let i = 0; i < P.heldOut; i++) t += learnTask(rules, markovTask(P.heldTaskSeeds + i), { init, maxSteps: P.maxSteps, seed: 5 + i }).steps;
  return t / P.heldOut;
}

function evolve(mutates) {
  const rand = rng(P.seed * 101 + 9);
  let parent = [{ ...NEUTRAL_RULE }, { ...NEUTRAL_RULE }];
  let init = null;
  const history = [];
  let gen1 = null;
  for (let g = 1; g <= P.generations; g++) {
    if (g === 1) gen1 = measure(parent, init);
    const tasks = Array.from({ length: P.tasksPerGeneration }, (_, i) => markovTask(P.trainTaskSeeds + g * 100 + i));
    const pool = [parent];
    if (mutates) for (let c = 0; c < P.children; c++) pool.push(parent.map((r) => mutateRule(r, rand, P.sigma)));
    let best = null;
    for (const rules of pool) {
      let steps = 0, last = null;
      for (let i = 0; i < tasks.length; i++) { const out = learnTask(rules, tasks[i], { init, maxSteps: P.maxSteps, seed: g * 10 + i }); steps += out.steps; last = out.brain; }
      if (!best || steps < best.steps) best = { rules, steps, brain: last };
    }
    parent = best.rules;
    init = best.brain;
    history.push({ generation: g, meanSteps: round(best.steps / tasks.length, 1), rules: parent.map((r) => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, round(v, 4)]))) });
    if (g % 10 === 0) console.log(`[${mutates ? 'evolving' : 'frozen'}] generation ${g}: ${history.at(-1).meanSteps} steps on its training languages`);
  }
  const gen50 = measure(parent, init);
  return { gen1: round(gen1, 1), gen50: round(gen50, 1), fall: round(1 - gen50 / gen1, 3), history };
}

const t0 = Date.now();
const control = evolve(false);
const treatment = evolve(true);
const margin = round(treatment.fall - control.fall, 3);
const pass = treatment.fall >= 0.5 && margin >= 0.25;
const result = {
  phase: 4, name: 'Learning to learn', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(),
  settings: P, seconds: Math.round((Date.now() - t0) / 1000),
  control: { arm: 'frozen rule (never mutates), same lineage and training', ...control },
  treatment: { arm: 'evolving plasticity rule', ...treatment },
  gate: { treatmentFall: treatment.fall, controlFall: control.fall, margin, status: pass ? 'pass' : 'fail' },
  note: 'Steps (batches of 16) for a fresh small brain to reach within 0.3 bits/char of a held-out language\'s exact entropy rate, capped at 1000.',
};
console.log(`wrote ${writeResult(4, result)}`);
updateGate(4, `steps fell ${(treatment.fall * 100).toFixed(0)}% (frozen-rule control ${(control.fall * 100).toFixed(0)}%), ${result.run} run`, result.gate.status);
console.log('gate 4:', result.gate.status, JSON.stringify(result.gate));
