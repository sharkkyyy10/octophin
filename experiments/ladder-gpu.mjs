// Ladder on the graphics card: the same no-book ladder as experiments/ladder.mjs (generated
// science tasks, sizes climbing 1 to 8 on a probe with its own seed, bound programs), but the
// creature's weights live on the GPU worker, which trains with large batches and answers many
// questions at once. Tasks, the calculator, the probe and the sealed test stay in JavaScript.
// Every arm runs for every character (no sparse gate), because the GPU makes that affordable.
//
// At the end the weights are saved and the JavaScript brain re-answers part of the sealed test
// with them: those answers must equal the GPU's, so the score is the JavaScript creature's too.
//
// --kind reader trains a small transformer instead (gpu/worker.py: attention over the whole window
// with a distance penalty, no absolute positions); it has no JavaScript counterpart, so the final
// JavaScript re-check does not apply to it.
//
//   OCTOPHIN_PY=<python with torch> node experiments/ladder-gpu.mjs [--minutes 240] [--H 1024] [--A 46] [--batch 512] [--name tag]
//   ... --kind reader [--D 256] [--layers 4] [--heads 4] [--lr 3e-4]
// --top 12 lets the families that have sizes past 8 (physics, chemistry) climb to 12 in training;
// the sealed test still scores sizes 1-8, and reader-check --beyond measures 9-16.
// --forged world/forged adds the forged families (sealed seed 43000): answered with their method when
// they have one (method.js, a calculator program), otherwise directly.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';
import * as B from '../brain/brain.js';
import { GpuBrain } from '../brain/gpu.js';
import { SCIENCE, SCIENCE_MAX, SCIENCE_LARGEST, BEYOND, SCIENCE_BEYOND, makeScience, makeScienceLarger, makeScienceBeyond } from '../world/science.js';
import { bindAllProgramFor, questionRuns, programAnswer, PROGRAM_MAX } from '../world/programs.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const P = {
  minutes: Number(a.minutes || 240), H: Number(a.H || 1024), A: Number(a.A || 46), n: Number(a.n || 128), seed: Number(a.seed || 1),
  kind: a.kind || 'window', D: Number(a.D || 256), layers: Number(a.layers || 4), heads: Number(a.heads || 4),
  batch: Number(a.batch || 512), lines: Number(a.lines || 256), lr: Number(a.lr || (a.kind === 'reader' ? 3e-4 : 1e-3)), probeEvery: Number(a.probeEvery || 5), probePer: 10, pass: 0.8,
  top: Number(a.top || SCIENCE_LARGEST), // how far the ladder may climb for families with sizes past 8
};
if (!['window', 'reader'].includes(P.kind)) throw new Error('--kind must be window or reader');
if (!(Number.isInteger(P.top) && P.top >= SCIENCE_LARGEST && P.top <= SCIENCE_BEYOND)) throw new Error(`--top must be a whole number from ${SCIENCE_LARGEST} to ${SCIENCE_BEYOND}`);
if (P.kind === 'reader' && P.D % P.heads !== 0) throw new Error('--D must divide by --heads');
for (const k of ['minutes', 'H', 'A', 'n', 'seed', 'batch', 'lines', 'lr', 'probeEvery', 'D', 'layers', 'heads']) if (!(P[k] > 0)) throw new Error(`--${k} must be a positive number`);
const cfg = { ...B.DEFAULT_CFG, n: P.n, H: P.H, A: P.A };
// --forged DIR adds the families in DIR (world/forged: each a folder with make.js), answered directly
// (the calculator knows only the science families); their sealed test has its own seed, 43000, so the
// science sealed test is exactly the one every earlier run took
const FORGED = {}, METHOD = {}; // a family with method.js is answered with its method, run by the calculator
if (a.forged) for (const d of fs.readdirSync(a.forged).sort()) {
  const file = path.resolve(a.forged, d, 'make.js'), meth = path.resolve(a.forged, d, 'method.js');
  if (!fs.existsSync(file)) continue;
  FORGED[d] = await import(pathToFileURL(file));
  if (fs.existsSync(meth)) METHOD[d] = await import(pathToFileURL(meth));
}
const FAMILIES = [...SCIENCE, ...Object.keys(FORGED)];
if (FAMILIES.length !== new Set(FAMILIES).size) throw new Error('a forged family shares a name with a science family');
const SIZES = Array.from({ length: SCIENCE_LARGEST }, (_, i) => i + 1);
const forgedTask = (f, size, r) => { const t = FORGED[f].make(Math.max(1, Math.min(SCIENCE_LARGEST, size)), r); return { q: `${f} ${t.q.join(' ')}=`, a: String(t.a) }; };
const task = (f, size, r) => FORGED[f] ? forgedTask(f, size, r) : (size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : size <= SCIENCE_LARGEST ? makeScienceLarger(f, size, r) : makeScienceBeyond(f, size, r));
const topOf = (f) => (BEYOND.includes(f) ? P.top : SCIENCE_LARGEST); // the sealed test stays at sizes 1-8
const correct = (f, t, out) => (METHOD[f] ? out.length < PROGRAM_MAX && programAnswer(f, out, questionRuns(t.q)) === t.a : FORGED[f] ? out === t.a : out.length < PROGRAM_MAX && programAnswer(f, out, questionRuns(t.q)) === t.a);
const rung = Object.fromEntries(FAMILIES.map((f) => [f, 1]));
const trainSize = (f, r) => (r() < 0.5 ? rung[f] : 1 + Math.floor(r() * rung[f]));

function batchText(r) {
  const pad = `${' '.repeat(P.n)}\n`;
  const lines = Array.from({ length: P.lines }, () => { const f = FAMILIES[Math.floor(r() * FAMILIES.length)]; const t = task(f, trainSize(f, r), r); return `${pad}${t.q}${METHOD[f] ? METHOD[f].program(questionRuns(t.q)) : FORGED[f] ? t.a : bindAllProgramFor(t.q)}\n`; });
  const text = lines.join(''), targets = [];
  let inA = false;
  for (let i = 1; i < text.length; i++) { if (text[i - 1] === '=') inA = true; if (inA) targets.push(i); if (text[i] === '\n') inA = false; }
  const tokens = B.encode(text);
  return { tokens, pos: Array.from({ length: P.batch }, () => targets[Math.floor(r() * targets.length)]) };
}

async function score(gpu, items) { // items: [{ f, t }] -> fraction correct, and the raw answers
  const outs = await gpu.answers(items.map((x) => x.t.q), PROGRAM_MAX);
  return { ok: items.map((x, i) => correct(x.f, x.t, outs[i])), outs };
}

const reader = P.kind === 'reader';
const js = reader ? null : B.createBrain(cfg, P.seed);
const gpu = reader
  ? await GpuBrain.startReader({ V: cfg.V, n: P.n, D: P.D, layers: P.layers, heads: P.heads }, { seed: P.seed, lr: P.lr })
  : await GpuBrain.start(js, { lr: P.lr });
const r = B.rng(5 + 1000 * (P.seed - 1)), probeRand = B.rng(2020 + P.seed);
const climbs = [], curve = [];
let steps = 0, trainMs = 0, next = batchText(r);
while (trainMs / 60000 < P.minutes) {
  const t1 = performance.now();
  for (let i = 0; i < 20; i++) {
    const cur = next, pending = gpu.train(cur.tokens, cur.pos);
    next = batchText(r); // build the next batch while the GPU trains on this one
    await pending;
    steps++;
  }
  const before = Math.floor(trainMs / (P.probeEvery * 60000));
  trainMs += performance.now() - t1;
  if (Math.floor(trainMs / (P.probeEvery * 60000)) > before) {
    const items = FAMILIES.flatMap((f) => Array.from({ length: P.probePer }, () => ({ f, t: task(f, rung[f], probeRand) })));
    const { ok } = await score(gpu, items);
    const at = {};
    for (const f of FAMILIES) { const mine = ok.filter((_, i) => items[i].f === f); at[f] = mine.filter(Boolean).length / mine.length; }
    for (const f of FAMILIES) if (at[f] >= P.pass && rung[f] < topOf(f)) { rung[f]++; climbs.push({ minutes: round(trainMs / 60000, 1), family: f, to: rung[f] }); }
    curve.push({ minutes: round(trainMs / 60000, 1), steps, examples: steps * P.batch, probeAtRung: round(SCIENCE.reduce((s, f) => s + at[f], 0) / SCIENCE.length, 3), ...(FAMILIES.length > SCIENCE.length ? { forgedAtRung: round(Object.keys(FORGED).reduce((s, f) => s + at[f], 0) / Object.keys(FORGED).length, 3) } : {}), rungs: { ...rung } });
    console.log(JSON.stringify(curve.at(-1)));
  }
}

// save the weights before the sealed test, so a failure there never loses the training
const save = process.env.OCTOPHIN_SAVE || `${fs.mkdtempSync('/tmp/octo-ladder-gpu-')}/w`;
await gpu.save(`${save}${reader ? '.pt' : '.f32'}`);
fs.writeFileSync(`${save}.json`, JSON.stringify({ cfg: reader ? { kind: 'reader', V: cfg.V, n: P.n, D: P.D, layers: P.layers, heads: P.heads } : cfg, mode: 'bindall', commit: commit(), steps }));

// sealed test: every family at every size 1-8, 20 questions each (seed 41000, as in ladder.mjs)
const sr = B.rng(41000), items = [];
for (const f of SCIENCE) for (const size of SIZES) for (let k = 0; k < 20; k++) items.push({ f, size, t: task(f, size, sr) });
const { ok, outs } = await score(gpu, items);
const byTask = {}, bySize = {};
for (const f of SCIENCE) { byTask[f] = {}; for (const size of SIZES) { const idx = items.map((x, i) => (x.f === f && x.size === size ? i : -1)).filter((i) => i >= 0); const v = idx.filter((i) => ok[i]).length / idx.length; byTask[f][size] = round(v, 3); bySize[size] = (bySize[size] || 0) + v / SCIENCE.length; } }
const reach = Object.fromEntries(SCIENCE.map((f) => { let s = 0; while (s < SCIENCE_LARGEST && byTask[f][s + 1] >= 0.5) s++; return [f, s]; }));

// forged families: their own sealed test (seed 43000), sizes 1-8, 20 questions each
let forged = null;
if (Object.keys(FORGED).length) {
  const fr = B.rng(43000), fitems = [];
  for (const f of Object.keys(FORGED)) for (const size of SIZES) for (let k = 0; k < 20; k++) fitems.push({ f, size, t: task(f, size, fr) });
  const fok = (await score(gpu, fitems)).ok, fby = {};
  for (const f of Object.keys(FORGED)) { fby[f] = {}; for (const size of SIZES) { const idx = fitems.map((x, i) => (x.f === f && x.size === size ? i : -1)).filter((i) => i >= 0); fby[f][size] = round(idx.filter((i) => fok[i]).length / idx.length, 3); } }
  const freach = Object.fromEntries(Object.keys(FORGED).map((f) => { let s = 0; while (s < SCIENCE_LARGEST && fby[f][s + 1] >= 0.5) s++; return [f, s]; }));
  forged = { families: Object.keys(FORGED).length, withMethod: Object.keys(METHOD), overall: round(fok.filter(Boolean).length / fok.length, 3), reach: freach, meanReach: round(Object.values(freach).reduce((x, y) => x + y, 0) / Object.keys(FORGED).length, 2), byTask: fby };
}

// the JavaScript brain, given the GPU's weights, must answer exactly as the GPU did
await gpu.stop();
let jsMatches = 'not applicable (a reader has no JavaScript counterpart)';
if (!reader) {
  const raw = fs.readFileSync(`${save}.f32`);
  js.params.set(new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4));
  const check = items.filter((_, i) => i % 28 === 0).map((x) => items.indexOf(x));
  jsMatches = `${check.filter((i) => answer(js, items[i].t.q, PROGRAM_MAX) === outs[i]).length}/${check.length}`;
}

const result = {
  name: `Ladder on the GPU (bindall, no books${a.name ? `, ${a.name}` : ''})`, date: new Date().toISOString(), commit: commit(),
  settings: P, params: gpu.info.params, steps, examples: steps * P.batch, finalRungs: rung, climbs, curve,
  sealed: { bySize: Object.fromEntries(Object.entries(bySize).map(([s, v]) => [s, round(v, 3)])), reach, meanReach: round(SCIENCE.reduce((s, f) => s + reach[f], 0) / SCIENCE.length, 2), byTask },
  forged,
  jsMatchesGpu: jsMatches,
  note: 'Same tasks, probe rule and sealed test (seed 41000) as experiments/ladder.mjs; all arms run (no sparse gate). jsMatchesGpu re-answers every 28th sealed question with the JavaScript brain from the saved weights.',
};
console.log(`wrote ${writeResult(`ladder-gpu${a.name ? `-${a.name}` : ''}`, result)}: ${result.params} weights, ${steps} steps, mean reach ${result.sealed.meanReach}, by size ${JSON.stringify(result.sealed.bySize)}, JS matches GPU ${result.jsMatchesGpu}${forged ? `, forged ${forged.families} families: overall ${forged.overall}, mean reach ${forged.meanReach}` : ''}`);
