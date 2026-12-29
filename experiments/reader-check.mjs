// Re-score a saved reader on fresh questions it has never seen: new seeds, more questions per
// cell than the sealed test. A reader has no JavaScript counterpart, so this is its cross-check:
// the weights are loaded from disk into a new worker, and the scores must hold up.
//   node experiments/reader-check.mjs --weights path/reader [--seeds 41001,41002] [--per 50]
// --beyond also scores sizes 9-16 (seed 51000) on the families that have them: sizes the reader
// never trained or was probed at. ceiling is the share whose own program fits the calculator.
import fs from 'node:fs';
import { GpuBrain } from '../brain/gpu.js';
import { SCIENCE, SCIENCE_MAX, SCIENCE_LARGEST, BEYOND, SCIENCE_BEYOND, makeScience, makeScienceLarger, makeScienceBeyond } from '../world/science.js';
import { questionRuns, programAnswer, bindAllProgramFor, PROGRAM_MAX } from '../world/programs.js';
import * as B from '../brain/brain.js';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
if (!a.weights) throw new Error('give --weights (the saved reader, without .pt)');
const meta = JSON.parse(fs.readFileSync(`${a.weights}.json`, 'utf8'));
const seeds = String(a.seeds || '41001,41002').split(',').map(Number), per = Number(a.per || 50);
const task = (f, size, r) => (size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r));
const SIZES = Array.from({ length: SCIENCE_LARGEST }, (_, i) => i + 1);

const gpu = await GpuBrain.startReader(meta.cfg, { weights: `${a.weights}.pt` });
const bySeed = {}, wrong = [];
for (const seed of seeds) {
  const r = B.rng(seed), items = [];
  for (const f of SCIENCE) for (const size of SIZES) for (let k = 0; k < per; k++) items.push({ f, size, t: task(f, size, r) });
  const outs = await gpu.answers(items.map((x) => x.t.q), PROGRAM_MAX);
  const ok = items.map((x, i) => outs[i].length < PROGRAM_MAX && programAnswer(x.f, outs[i], questionRuns(x.t.q)) === x.t.a);
  const byTask = {}, bySize = {};
  for (const f of SCIENCE) {
    byTask[f] = {};
    for (const size of SIZES) {
      const idx = items.map((x, i) => (x.f === f && x.size === size ? i : -1)).filter((i) => i >= 0);
      byTask[f][size] = round(idx.filter((i) => ok[i]).length / idx.length, 3);
      bySize[size] = round((bySize[size] || 0) + byTask[f][size] / SCIENCE.length, 3);
    }
  }
  const overall = round(ok.filter(Boolean).length / ok.length, 3);
  bySeed[seed] = { overall, bySize, byTask };
  for (let i = 0; i < items.length && wrong.length < 12; i++) if (!ok[i] && items[i].size >= 6) wrong.push({ q: items[i].t.q, expected: items[i].t.a, wrote: outs[i] });
  console.log(`seed ${seed}: ${overall} overall, by size ${JSON.stringify(bySize)}`);
}
let beyond = null;
if (a.beyond) {
  const r = B.rng(51000), items = [];
  for (const f of BEYOND) for (let size = SCIENCE_LARGEST + 1; size <= SCIENCE_BEYOND; size++) for (let k = 0; k < per; k++) items.push({ f, size, t: makeScienceBeyond(f, size, r) });
  const outs = await gpu.answers(items.map((x) => x.t.q), PROGRAM_MAX);
  beyond = {};
  for (const f of BEYOND) {
    beyond[f] = {};
    for (let size = SCIENCE_LARGEST + 1; size <= SCIENCE_BEYOND; size++) {
      const idx = items.map((x, i) => (x.f === f && x.size === size ? i : -1)).filter((i) => i >= 0);
      const right = idx.filter((i) => outs[i].length < PROGRAM_MAX && programAnswer(f, outs[i], questionRuns(items[i].t.q)) === items[i].t.a).length;
      const fits = idx.filter((i) => bindAllProgramFor(items[i].t.q).length <= PROGRAM_MAX).length;
      beyond[f][size] = { right: round(right / idx.length, 3), ceiling: round(fits / idx.length, 3) };
    }
    console.log(`beyond ${f}: ${Object.entries(beyond[f]).map(([s, v]) => `${s}:${Math.round(100 * v.right)}`).join(' ')}`);
  }
}
await gpu.stop();
const result = {
  name: 'Saved reader on fresh questions', date: new Date().toISOString(), commit: commit(), weights: meta, params: gpu.info.params, seeds, perCell: per, bySeed, beyond, wrongSamples: wrong,
  note: 'Seeds never used in training, probing or the sealed test; beyond (seed 51000) uses sizes 9-16, never trained or probed, with ceiling the share whose reference program fits the calculator. Weights loaded from disk into a new worker; greedy answers, scored by the strict calculator.',
};
console.log(`wrote ${writeResult(`reader-check${a.name ? `-${a.name}` : ''}`, result)}`);
