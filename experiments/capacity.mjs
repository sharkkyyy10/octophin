// Capacity experiment: is a wider creature smarter for the same compute? Two creatures from the
// same parent get the same wall-clock training time on the current book: one keeps its hidden
// size, the other is widened (function-preserving) first. Both are scored on the secret exams.
//
//   node experiments/capacity.mjs [--seconds 180]
import * as B from '../brain/brain.js';
import { args, commit, examKey, round, writeResult } from './lib.mjs';

const a = args();
const seconds = Number(a.seconds || 180);
const C = await import('../ci/common.mjs');
const stages = C.loadStages();
const stage = 1;

const parent = C.newCreature().hemis.L;
{
  const t = new B.Trainer(parent, { lr: 4e-3 });
  const s = C.makeSampler(stages, stage, 0, B.rng(1));
  for (let i = 0; i < 300; i++) { const [tk, ps] = s(32); t.step(tk, ps); }
}

function run(brain, label) {
  const tr = new B.Trainer(brain, { lr: 2e-3 });
  const s = C.makeSampler(stages, stage, C.SETTINGS.replayFrac, B.rng(7));
  const t0 = Date.now();
  let steps = 0;
  while ((Date.now() - t0) / 1000 < seconds) { const [tk, ps] = s(32); tr.step(tk, ps); steps++; }
  const fit = C.bothExams(brain, stages, stage);
  console.log(`${label}: ${steps} steps, exam A ${fit.A.mean}, exam B ${fit.B.mean} bits/char`);
  return { hidden: brain.cfg.H, params: brain.params.length, steps, examA: fit.A.mean, examB: fit.B.mean };
}

const base = run(B.cloneBrain(parent), `hidden ${parent.cfg.H}`);
const wide = run(B.widenArms(B.cloneBrain(parent), C.SETTINGS.hiddenSize, B.rng(2)), `hidden ${C.SETTINGS.hiddenSize}`);
const result = {
  name: 'Capacity', date: new Date().toISOString(), commit: commit(), examKey: examKey(), seconds, lesson: stages[stage].name,
  control: base, widened: wide, gainExamB: round(base.examB - wide.examB),
  verdict: wide.examB < base.examB ? 'wider is smarter for the same compute' : 'wider is not smarter for the same compute',
};
console.log(`wrote ${writeResult('-capacity', result)}: ${result.verdict} (${result.gainExamB} bits/char on exam B)`);
