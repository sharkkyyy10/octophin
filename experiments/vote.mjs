// Vote: more thinking at test time, with no answer key. A trained creature (weights saved by
// experiments/programs.mjs) answers each sealed question K times by sampling; the answers are
// turned into results (a program's result comes from the calculator) and the most common result is
// its answer. The greedy single answer is scored on the same questions for comparison. Nothing
// here sees the right answer before scoring. A third score, symmetry, answers the question and its
// rewrites with the same answer (world/symmetry.js) greedily and takes the most common result.
//
//   node experiments/vote.mjs --brain <prefix> [--K 16] [--temp 0.7] [--per 20]
import fs from 'node:fs';
import * as B from '../brain/brain.js';
import { SCIENCE, SCIENCE_MAX, makeScience, makeScienceLarger } from '../world/science.js';
import { programAnswer, questionNumbers, questionRuns, PROGRAM_MAX } from '../world/programs.js';
import { variants, majority } from '../world/symmetry.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = { brain: a.brain, K: Number(a.K || 16), temp: Number(a.temp || 0.7), per: Number(a.per || 20) };
if (!P.brain) throw new Error('--brain <prefix> is required');
for (const k of ['K', 'temp', 'per']) if (!(P[k] > 0)) throw new Error(`--${k} must be a positive number`);
const meta = JSON.parse(fs.readFileSync(`${P.brain}.json`, 'utf8'));
const brain = B.createBrain(meta.cfg, 1);
const raw = fs.readFileSync(`${P.brain}.f32`);
if (raw.byteLength !== brain.params.byteLength) throw new Error('weights do not match the saved shape');
brain.params.set(new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4));
const program = meta.mode !== 'direct';
const MAX = program ? PROGRAM_MAX : 24;
const bind = (q) => (meta.mode === 'bound' ? questionNumbers(q) : meta.mode === 'bindall' ? questionRuns(q) : []);

// one sampled answer at the given temperature; null when it reaches the length limit
export function sampleAnswer(b, q, maxLen, temp, rand) {
  const n = b.cfg.n, L = B.layout(b.cfg), S = B.makeScratch(b.cfg);
  const ctx = Array.from(B.encode(`${' '.repeat(n)}\n${q}`));
  const w = new Float64Array(b.cfg.V);
  let out = '';
  for (let i = 0; i < maxLen; i++) {
    const p = B.forwardInto(b, L, Uint8Array.from(ctx.slice(-n).concat([0])), n, S);
    let sum = 0;
    for (let v = 0; v < b.cfg.V; v++) { w[v] = Math.exp(Math.log(Math.max(p[v], 1e-30)) / temp); sum += w[v]; }
    let x = rand() * sum, pick = b.cfg.V - 1;
    for (let v = 0; v < b.cfg.V; v++) { x -= w[v]; if (x <= 0) { pick = v; break; } }
    if (pick === 0) return out;
    out += B.decode([pick]);
    ctx.push(pick);
  }
  return null;
}
const result = (f, out, q) => (out === null || out.length >= MAX ? null : program ? programAnswer(f, out, bind(q)) : out);

function score(seed, sizes) {
  const r = B.rng(seed), rs = B.rng(seed + 7), rv = B.rng(seed + 11);
  const cell = {};
  let g = 0, v = 0, y = 0, n = 0;
  for (const f of SCIENCE) for (const size of sizes) {
    let cg = 0, cv = 0, cy = 0;
    for (let k = 0; k < P.per; k++) {
      const t = size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r);
      const first = result(f, answer(brain, t.q, MAX), t.q);
      if (first === t.a) cg++;
      const vs = variants(t.q, rv);
      if (majority([first, ...vs.slice(1).map((q) => result(f, answer(brain, q, MAX), q))]) === t.a) cy++;
      const counts = new Map();
      for (let j = 0; j < P.K; j++) { const x = result(f, sampleAnswer(brain, t.q, MAX, P.temp, rs), t.q); if (x !== null) counts.set(x, (counts.get(x) || 0) + 1); }
      let best = null, bc = 0;
      for (const [x, c] of counts) if (c > bc) { best = x; bc = c; } // first most common wins ties
      if (best === t.a) cv++;
    }
    cell[`${f}:${size}`] = { greedy: round(cg / P.per, 3), vote: round(cv / P.per, 3), symmetry: round(cy / P.per, 3) };
    g += cg; v += cv; y += cy; n += P.per;
  }
  return { greedy: round(g / n, 3), vote: round(v / n, 3), symmetry: round(y / n, 3), byCell: cell };
}

const out = {
  name: `Vote at test time (${meta.mode} answers)`, date: new Date().toISOString(), commit: commit(), settings: P,
  trainedAt: meta.commit, trainSteps: meta.steps,
  practised: score(31337, [1, 2, 3, 4]), larger: score(31338, [5, 6, 8]),
  note: 'Same sealed seeds as experiments/programs.mjs. Greedy is the single most likely answer; vote is the most common result of K sampled answers. No answer key is used before scoring.',
};
const name = P.brain.split('/').pop();
console.log(`wrote ${writeResult(`vote-${name}`, out)}: practised greedy ${out.practised.greedy} vote ${out.practised.vote} symmetry ${out.practised.symmetry}; larger greedy ${out.larger.greedy} vote ${out.larger.vote} symmetry ${out.larger.symmetry}`);
