// Programs: does a creature do better on maths, physics and chemistry if it writes the method
// (a short program a strict calculator runs) instead of the digits? Two creatures of one size see
// the same questions for the same training time; one is trained on the answers, the other on the
// canonical programs. Both are scored on one sealed test (fixed seed, never used for decisions):
// the practised sizes and larger sizes neither has seen. A direct answer counts when it equals the
// right answer; a program counts when the calculator's result equals it.
//
// Each training line starts from the same blank window the test uses, so neither mode learns from
// earlier lines it will not have at test time. Building batches is not counted as training time.
// An answer that reaches the length limit without ending does not count.
// --mode bound trains on the laws with variables ($1*$2: the calculator binds the question's
// numbers), so the creature states the method without copying digits; the chemistry families
// (atoms, mass) keep their numeric programs because a formula is not a number. --mode bindall also
// binds the counts inside formulas, so chemistry programs name the atomic masses and point at the
// counts ($k is the k-th number written anywhere in the question).
//
//   node experiments/programs.mjs --mode direct|program|bound|bindall [--minutes 120] [--H 256] [--A 2] [--n 128] [--seed 1]
//   OCTOPHIN_SAVE=<file prefix> also writes the trained weights (<prefix>.f32 and <prefix>.json)
import fs from 'node:fs';
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { writeFloats } from '../brain/save.js';
import { SCIENCE, SCIENCE_MAX, makeScience, makeScienceLarger } from '../world/science.js';
import { programFor, boundProgramFor, bindAllProgramFor, questionNumbers, questionRuns, programAnswer, PROGRAM_MAX } from '../world/programs.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = { mode: a.mode, minutes: Number(a.minutes || 120), H: Number(a.H || 256), A: Number(a.A || 2), n: Number(a.n || 128), seed: Number(a.seed || 1), batch: 32, lr: 1e-3, every: 15 };
if (!['direct', 'program', 'bound', 'bindall'].includes(P.mode)) throw new Error('--mode must be direct, program, bound or bindall');
for (const k of ['minutes', 'H', 'A', 'n', 'seed']) if (!(P[k] > 0)) throw new Error(`--${k} must be a positive number`);
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
const PRACTISED = [1, 2, 3, 4];
const LARGER = [5, 6, 8];
// families where the calculator has an operator for the whole task, and families where the
// creature must know a formula, a parse or a table
const OPERATOR = ['gcd', 'mod', 'prime', 'pow'];
const TARGET = { direct: (t) => t.a, program: (t) => programFor(t.q), bound: (t) => boundProgramFor(t.q), bindall: (t) => bindAllProgramFor(t.q) };
const target = TARGET[P.mode];
const bind = (q) => (P.mode === 'bound' ? questionNumbers(q) : P.mode === 'bindall' ? questionRuns(q) : []);

function batchText(r) {
  const lines = Array.from({ length: 32 }, () => {
    const f = SCIENCE[Math.floor(r() * SCIENCE.length)];
    const t = makeScience(f, 1 + Math.floor(r() * SCIENCE_MAX[f]), r);
    return `${t.q}${target(t)}\n`;
  });
  const pad = `${' '.repeat(P.n)}\n`;
  const text = lines.map((l) => pad + l).join('');
  const targets = [];
  let inA = false;
  for (let i = 1; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  return { tokens: B.encode(text), targets };
}

function score(brain, seed, sizes, perCell) {
  const r = B.rng(seed), byTask = {};
  let ok = 0, n = 0, op = 0, opN = 0, fo = 0, foN = 0;
  for (const f of SCIENCE) {
    byTask[f] = {};
    for (const size of sizes) {
      let c = 0;
      for (let k = 0; k < perCell; k++) {
        const t = size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r);
        const max = P.mode === 'direct' ? 24 : PROGRAM_MAX;
        const out = answer(brain, t.q, max);
        const got = out.length >= max ? null : P.mode === 'direct' ? out : programAnswer(f, out, bind(t.q));
        if (got === t.a) c++;
      }
      byTask[f][size] = round(c / perCell, 3);
      ok += c; n += perCell;
      if (OPERATOR.includes(f)) { op += c; opN += perCell; } else { fo += c; foN += perCell; }
    }
  }
  return { overall: round(ok / n, 3), operatorFamilies: round(op / opN, 3), formulaFamilies: round(fo / foN, 3), byTask };
}

const brain = B.createBrain(cfg, P.seed), tr = new B.Trainer(brain, { lr: P.lr }), r = B.rng(5 + 1000 * (P.seed - 1)); // one seed gives both modes the same questions
const curve = [];
let tb = batchText(r), steps = 0, trainMs = 0;
while (trainMs / 60000 < P.minutes) {
  const t1 = performance.now();
  for (let i = 0; i < 40; i++) {
    const pos = Array.from({ length: P.batch }, () => tb.targets[Math.floor(r() * tb.targets.length)]);
    tr.step(pos.map(() => tb.tokens), pos);
    steps++;
  }
  const before = Math.floor(trainMs / (P.every * 60000));
  trainMs += performance.now() - t1; // batches and checkpoints are not training time
  tb = batchText(r);
  if (Math.floor(trainMs / (P.every * 60000)) > before) {
    const s = score(brain, 1717, PRACTISED, 4); // its own seed, separate from the sealed test
    curve.push({ minutes: round(trainMs / 60000, 1), steps, practised: s.overall, operator: s.operatorFamilies, formula: s.formulaFamilies });
    console.log(JSON.stringify(curve.at(-1)));
  }
}
const practised = score(brain, 31337, PRACTISED, 20), larger = score(brain, 31338, LARGER, 20);
const result = {
  name: `Programs (${P.mode} answers)`, date: new Date().toISOString(), commit: commit(),
  settings: P, params: brain.params.length, steps, curve, practised, larger,
  note: 'Exact-match accuracy on the sealed science test (seeds 31337 practised, 31338 larger). In program mode the creature writes a program and a strict calculator runs it; operator families are those where the calculator has an operator for the whole task (gcd, mod, prime, pow).',
};
// the result first, so a failure while saving weights never loses the sealed scores
console.log(`wrote ${writeResult(`programs-${P.mode}${P.seed > 1 ? `-seed${P.seed}` : ''}`, result)}: ${brain.params.length} parameters, ${steps} steps, practised ${practised.overall} (formula ${practised.formulaFamilies}), larger ${larger.overall} (formula ${larger.formulaFamilies})`);
if (process.env.OCTOPHIN_SAVE) {
  writeFloats(`${process.env.OCTOPHIN_SAVE}.f32`, brain.params);
  fs.writeFileSync(`${process.env.OCTOPHIN_SAVE}.json`, JSON.stringify({ cfg, mode: P.mode, commit: result.commit, steps }));
}
