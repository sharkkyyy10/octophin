// feed.js — one visitor's contribution, shared by the browser worker and CI. Training is
// deterministic given (creature, lesson, arm, seed, steps), so CI can re-run any update from
// its recorded seed and step count and check that it reproduces.
import * as B from './brain.js';

export function pickArm(arms, rand) {
  return Math.min(arms - 1, Math.floor(rand() * arms));
}

// Train one arm of `hemisphere`. Stops after `steps` steps, or when `seconds` have passed.
export function trainArm(creature, hemisphere, gen, lesson, opts = {}) {
  const brain0 = creature.hemis[hemisphere];
  if (!brain0) throw new Error(`no ${hemisphere} hemisphere`);
  const brain = B.cloneBrain(brain0);
  const n = brain.cfg.n;
  const tokens = B.encode(lesson);
  if (tokens.length < n + 2) throw new Error('the lesson is too short to learn from');
  const seed = opts.seed ?? Math.floor(Math.random() * 2 ** 31);
  const rand = B.rng(seed);
  const arm = opts.arm ?? pickArm(brain.cfg.A, rand);
  const before = new Float32Array(B.armSlice(brain, arm));
  const trainer = new B.Trainer(brain, { lr: opts.lr ?? 1e-3, train: { embed: false, gate: false, arms: [arm] } });
  const now = opts.now ?? (() => (typeof performance !== 'undefined' ? performance.now() : Date.now()));
  const batch = opts.batch ?? 32;
  const maxSteps = opts.steps ?? Infinity;
  const t0 = now();
  let steps = 0, running = 0, lastReport = t0;
  while (steps < maxSteps && (opts.seconds === undefined || now() - t0 < opts.seconds * 1000)) {
    const toks = [], poss = [];
    for (let i = 0; i < batch; i++) { toks.push(tokens); poss.push(n + Math.floor(rand() * (tokens.length - n))); }
    const loss = trainer.step(toks, poss);
    running = steps === 0 ? loss : running * 0.95 + loss * 0.05;
    steps++;
    const t = now();
    if (opts.onProgress && t - lastReport > 250) { lastReport = t; opts.onProgress({ steps, elapsed: (t - t0) / 1000, bpc: running / Math.LN2 }); }
  }
  const { scale, q } = B.quantizeDelta(B.armSlice(brain, arm), before);
  return { update: { gen, hemisphere, arm, scale, q: B.bytesToBase64(q), seed, steps }, steps, bpc: running / Math.LN2 };
}

// How far apart two quantised updates are: relative L2 distance of their deltas.
export function updateDistance(a, b) {
  const qa = B.base64ToBytes(a.q), qb = B.base64ToBytes(b.q);
  if (qa.length !== qb.length) return Infinity;
  const da = B.dequantize(new Int8Array(qa.buffer, qa.byteOffset, qa.length), a.scale);
  const db = B.dequantize(new Int8Array(qb.buffer, qb.byteOffset, qb.length), b.scale);
  let diff = 0, norm = 0;
  for (let i = 0; i < da.length; i++) { diff += (da[i] - db[i]) ** 2; norm += db[i] ** 2; }
  return Math.sqrt(diff) / Math.max(Math.sqrt(norm), 1e-12);
}
