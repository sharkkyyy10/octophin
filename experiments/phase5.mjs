// Phase 5 experiment: abstraction on ARC-AGI-2. The arms' proposal prior learns, from the
// public training set only, which DSL primitives solve which kinds of task. Every candidate
// program is checked on a task's training pairs before it may answer; two attempts per test.
// Ten generations: each adds 100 more training tasks to what the prior has learned, then the
// creature is scored on the public evaluation set (never trained on) with a fixed budget of
// candidate checks. Control: the same DSL search in uniform random order, same budget.
// Gate: beats the uniform control by at least 5 tasks, and the score rises across the 10
// generations.
//
//   node experiments/phase5.mjs --quick
import { ProposalPrior, enumerate, score, search, uniformOrder, verify } from '../world/arc.js';
import { loadTraining } from '../world/arc-data.js';
import { args, commit, round, updateGate, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = { generations: 10, perGeneration: 100, budget: Number(a.budget || 60), controlSeeds: quick ? 3 : 10, depth: 2 };

// --- training: the evaluation set is not loaded until training is finished ---
const training = Object.entries(loadTraining());
const all = enumerate(P.depth);
const solutions = new Map();
for (const [id, task] of training) {
  for (const prog of all) if (verify(prog, task)) { solutions.set(id, prog); break; }
}
console.log(`training: ${solutions.size} of ${training.length} tasks have a DSL program (depth ${P.depth})`);

// --- evaluation ---
const { loadEvaluation } = await import('../world/arc-data.js');
const evaluation = Object.entries(loadEvaluation());
const scoreWith = (orderFor) => evaluation.reduce((t, [, task]) => t + score(task, search(task, orderFor(task), P.budget).found), 0);

const prior = new ProposalPrior();
const curve = [];
for (let g = 1; g <= P.generations; g++) {
  for (const [id, task] of training.slice((g - 1) * P.perGeneration, g * P.perGeneration)) if (solutions.has(id)) prior.learn(task, solutions.get(id));
  const s = scoreWith((task) => prior.order(task, P.depth));
  curve.push({ generation: g, trainingTasksSeen: g * P.perGeneration, programsLearned: prior.solved, evaluationScore: round(s, 2) });
  console.log(`generation ${g}: prior learned from ${prior.solved} solved tasks; evaluation score ${round(s, 2)} / ${evaluation.length}`);
}
const control = [];
for (let seed = 1; seed <= P.controlSeeds; seed++) { const order = uniformOrder(seed, P.depth); control.push(round(scoreWith(() => order), 2)); }
const controlMean = round(control.reduce((x, y) => x + y, 0) / control.length, 2);
const final = curve.at(-1).evaluationScore;
const rises = final > curve[0].evaluationScore;
const pass = final - controlMean >= 5 && rises;
const result = {
  phase: 5, name: 'Abstraction', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(),
  settings: { ...P, programs: all.length }, data: 'ARC-AGI-2 public training (1,000) and public evaluation (120)',
  trainingTasksWithProgram: solutions.size,
  treatment: { arm: 'arms\' proposal prior + verifier', curve, final },
  control: { arm: 'uniform DSL search, same budget', scoresBySeed: control, mean: controlMean },
  gate: { margin: round(final - controlMean, 2), rises, status: pass ? 'pass' : 'fail' },
  note: 'Scores are official-style: per task, the share of test outputs matched by one of two attempts, summed over the 120 evaluation tasks.',
};
console.log(`wrote ${writeResult(5, result)}`);
updateGate(5, `${final} of 120 evaluation tasks vs ${controlMean} for uniform search (${result.run} run)`, result.gate.status);
console.log('gate 5:', result.gate.status, JSON.stringify(result.gate));
