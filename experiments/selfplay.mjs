// Self-play experiment: an endless curriculum of tasks with exact answers (addition, reversal,
// sorting, counting). The Goldilocks creature practises where it succeeds about half the time
// (its controller climbs after successes and falls back after failures, from its own probes);
// the twin practises uniformly random difficulty. Same wall-clock compute, probes included.
// Both are scored on a sealed test (fixed seed, never used for any decision), including lengths
// beyond what most of practice covers. No human text is involved at all.
//
//   node experiments/selfplay.mjs --quick
import * as B from '../brain/brain.js';
import { FAMILIES, MAX_LEVEL, makeTask, line, Goldilocks } from '../world/selfplay.js';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
const P = { seconds: quick ? 240 : 1800, chunkSteps: 150, batch: 32, n: 32, probe: 12, seed: 1, lr: 3e-3 };
const cfg = { ...B.DEFAULT_CFG, n: P.n, A: 3 };
const SEALED = { add: [1, 2, 3, 4, 6, 8], reverse: [2, 4, 6, 8, 12], sort: [2, 4, 6, 8, 12], count: [2, 4, 8, 12, 16] };

// Greedy answer: read the question, then emit the most likely character until a newline.
export function answer(brain, q, maxLen = 32) {
  const n = brain.cfg.n, L = B.layout(brain.cfg), S = B.makeScratch(brain.cfg);
  const ctx = Array.from(B.encode(`${' '.repeat(n)}\n${q}`));
  let out = '';
  for (let i = 0; i < maxLen; i++) {
    const buf = Uint8Array.from(ctx.slice(-n).concat([0]));
    const p = B.forwardInto(brain, L, buf, n, S);
    let best = 0;
    for (let v = 1; v < brain.cfg.V; v++) if (p[v] > p[best]) best = v;
    if (best === 0) break; // newline
    out += B.decode([best]);
    ctx.push(best);
  }
  return out;
}

// One practice chunk: lines from `next()`, training only on answer characters and the newline.
function practise(trainer, next, rand) {
  const lines = [];
  for (let i = 0; i < 64; i++) lines.push(line(next()));
  const text = `${' '.repeat(P.n)}\n${lines.join('')}`;
  const tokens = B.encode(text);
  const targets = [];
  let inAnswer = false;
  for (let i = P.n; i < text.length; i++) {
    if (text[i - 1] === '=') inAnswer = true;
    if (inAnswer) targets.push(i);
    if (text[i] === '\n') inAnswer = false;
  }
  for (let s = 0; s < P.chunkSteps; s++) {
    const pos = Array.from({ length: P.batch }, () => targets[Math.floor(rand() * targets.length)]);
    trainer.step(pos.map(() => tokens), pos);
  }
}

function sealedScore(brain) {
  const r = B.rng(999), out = {};
  let total = 0, n = 0;
  for (const f of FAMILIES) {
    out[f] = {};
    for (const level of SEALED[f]) {
      let ok = 0;
      for (let k = 0; k < 10; k++) { const t = makeTask(f, level, r); if (answer(brain, t.q) === t.a) ok++; }
      out[f][level] = ok / 10;
      total += ok; n += 10;
    }
  }
  return { byTask: out, overall: round(total / n, 3) };
}

function run(goldilocks) {
  const rand = B.rng(P.seed * 31 + 7);
  const brain = B.createBrain(cfg, P.seed);
  const tr = new B.Trainer(brain, { lr: P.lr });
  const ctl = new Goldilocks(FAMILIES);
  const next = goldilocks
    ? () => { const { family, level } = ctl.pick(rand); return makeTask(family, level, rand); }
    : () => { const f = FAMILIES[Math.floor(rand() * FAMILIES.length)]; return makeTask(f, 1 + Math.floor(rand() * MAX_LEVEL[f]), rand); };
  const curve = [];
  const t0 = Date.now();
  let chunks = 0, paused = 0; // time spent on the sealed checkpoints does not count as practice
  const elapsed = () => (Date.now() - t0 - paused) / 1000;
  while (elapsed() < P.seconds) {
    practise(tr, next, rand);
    chunks++;
    if (goldilocks) for (const f of FAMILIES) for (let k = 0; k < P.probe / FAMILIES.length; k++) {
      const level = ctl.level(f), t = makeTask(f, level, rand);
      ctl.record(f, level, answer(brain, t.q) === t.a);
    }
    if (chunks % 10 === 0) {
      const tp = Date.now();
      const s = sealedScore(brain);
      paused += Date.now() - tp;
      curve.push({ seconds: Math.round(elapsed()), sealed: s.overall, levels: goldilocks ? Object.fromEntries(FAMILIES.map((f) => [f, ctl.level(f)])) : null });
      console.log(`[${goldilocks ? 'goldilocks' : 'uniform'}] ${curve.at(-1).seconds}s: sealed ${s.overall}${goldilocks ? ` levels ${JSON.stringify(curve.at(-1).levels)}` : ''}`);
    }
  }
  return { final: sealedScore(brain), curve, chunks };
}

if (process.argv[1] && process.argv[1].endsWith('selfplay.mjs')) {
  const t0 = Date.now();
  const gold = run(true);
  const uni = run(false);
  const rises = gold.curve.length >= 1 && gold.final.overall > gold.curve[0].sealed;
  const result = {
    name: 'Self-play (Goldilocks curriculum)', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(),
    settings: P, sealedTest: SEALED, seconds: Math.round((Date.now() - t0) / 1000),
    goldilocks: gold, uniform: uni,
    verdict: { goldilocksBeatsUniform: gold.final.overall > uni.final.overall, sealedScoreRises: rises },
    note: 'Exact-match accuracy on the sealed test (10 tasks per family and length, fixed seed). Context window 32 characters; questions longer than that cannot be fully seen.',
  };
  console.log(`wrote ${writeResult('-selfplay', result)}: goldilocks ${gold.final.overall}, uniform ${uni.final.overall}`);
}
