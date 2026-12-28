// GPU check: the GPU worker must compute what the JavaScript brain computes. From the same
// weights, both take the same training steps; then they answer the same questions greedily.
//   OCTOPHIN_PY=<python with torch> node experiments/gpu-check.mjs
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { GpuBrain } from '../brain/gpu.js';
import { SCIENCE, makeScience } from '../world/science.js';
import { programFor } from '../world/programs.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const cfg = { ...B.DEFAULT_CFG, n: Number(a.n || 64), H: Number(a.H || 128), A: Number(a.A || 3) };
const r = B.rng(3);
const lines = Array.from({ length: 400 }, () => { const f = SCIENCE[Math.floor(r() * SCIENCE.length)]; const t = makeScience(f, 1 + Math.floor(r() * 3), r); return `${t.q}${programFor(t.q)}\n`; });
const tokens = B.encode(`${' '.repeat(cfg.n)}\n${lines.join('')}`);
const js = B.createBrain(cfg, 7), tr = new B.Trainer(js, { lr: 2e-3 });
const gpu = await GpuBrain.start(js, { lr: 2e-3 });
let maxLossGap = 0;
for (let s = 0; s < 300; s++) { // same batches on both sides
  const pos = Array.from({ length: 32 }, () => cfg.n + 1 + Math.floor(r() * (tokens.length - cfg.n - 1)));
  const lj = tr.step(pos.map(() => tokens), pos), lg = await gpu.train(tokens, pos);
  if (s % 50 === 0) maxLossGap = Math.max(maxLossGap, Math.abs(lj - lg));
}
const tmp = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'octo-chk-')), 'w.f32');
await gpu.save(tmp);
const gw = new Float32Array(fs.readFileSync(tmp).buffer.slice(0));
let num = 0, den = 0;
for (let i = 0; i < gw.length; i++) { num += (gw[i] - js.params[i]) ** 2; den += js.params[i] ** 2; }
const qs = Array.from({ length: 120 }, () => { const f = SCIENCE[Math.floor(r() * SCIENCE.length)]; return makeScience(f, 1 + Math.floor(r() * 3), r).q; });
const ga = await gpu.answers(qs, 60), ja = qs.map((q) => answer(js, q, 60));
// the GPU's own weights answered by the JS brain must give exactly the GPU's answers
const back = B.createBrain(cfg, 1); back.params.set(gw);
const same = qs.filter((q, i) => answer(back, q, 60) === ga[i]).length;
const agree = qs.filter((_, i) => ga[i] === ja[i]).length;
await gpu.stop();
fs.rmSync(path.dirname(tmp), { recursive: true, force: true });
const result = {
  name: 'GPU worker against the JavaScript brain', date: new Date().toISOString(), commit: commit(), device: gpu.info.device, cfg, steps: 300,
  weightsRelativeDifference: Number(Math.sqrt(num / den).toExponential(2)), maxReportedLossGapNats: round(maxLossGap, 4),
  sameAnswersFromGpuWeights: `${same}/${qs.length}`, answersAgreeAfter300IndependentSteps: `${agree}/${qs.length}`,
  note: 'Both sides start from the same weights and take the same 300 batches. Reported loss differs by design (the JS report adds 1e-12 inside the log); gradients are exact on both. Float32 rounding makes the two trajectories drift slowly apart.',
};
console.log(JSON.stringify(result));
if (a.write) console.log(`wrote ${writeResult('gpu-check', result)}`);
