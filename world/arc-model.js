// arc-model.js — a small neural network trained from scratch on ONE task's own training pairs at
// solve time (Phase 5, research direction 2). It predicts each output cell from a one-hot 5 x 5
// window of input colours plus edge features. Training uses random rotations, reflections and
// relabellings of the non-background colours, so it learns the rule rather than the colours;
// prediction averages the 8 orientations. It answers only if it reproduces every training pair
// exactly. Deterministic (seeded), and bounded in steps and time. Pure JavaScript.
import { rng } from '../brain/brain.js';
import { D4, permuteColours, randomPerm, invertPerm } from './arc-augment.js';

const R = 2; // window radius: 5 x 5
const WIN = (2 * R + 1) ** 2;
const IN = WIN * 11 + 4; // 10 colours + "outside" per window cell, plus 4 edge flags
const HID = 64;
const H = (g) => g.length;
const W = (g) => g[0].length;
const same = (a, b) => a.length === b.length && a.every((r, y) => r.length === b[y].length && r.every((v, x) => v === b[y][x]));

function background(g) {
  const c = new Array(10).fill(0);
  for (const r of g) for (const v of r) c[v]++;
  return c.indexOf(Math.max(...c));
}

// Active input indices of one cell (the input is one-hot, so only these are 1).
function active(g, y, x) {
  const idx = [];
  let k = 0;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++, k++) {
    const yy = y + dy, xx = x + dx;
    const v = yy < 0 || xx < 0 || yy >= H(g) || xx >= W(g) ? 10 : g[yy][xx];
    idx.push(k * 11 + v);
  }
  const base = WIN * 11;
  if (y === 0) idx.push(base);
  if (y === H(g) - 1) idx.push(base + 1);
  if (x === 0) idx.push(base + 2);
  if (x === W(g) - 1) idx.push(base + 3);
  return idx;
}

function createNet(rand) {
  const g = () => { const u = Math.max(rand(), 1e-12), v = rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const W1 = new Float32Array(HID * IN).map(() => g() * 0.15), b1 = new Float32Array(HID);
  const W2 = new Float32Array(10 * HID).map(() => g() * 0.15), b2 = new Float32Array(10);
  return { W1, b1, W2, b2 };
}

function forward(net, idx, h, p) {
  for (let j = 0; j < HID; j++) {
    let s = net.b1[j];
    const row = j * IN;
    for (const i of idx) s += net.W1[row + i];
    h[j] = Math.tanh(s);
  }
  let m = -Infinity;
  for (let c = 0; c < 10; c++) {
    let s = net.b2[c];
    for (let j = 0; j < HID; j++) s += net.W2[c * HID + j] * h[j];
    p[c] = s;
    if (s > m) m = s;
  }
  let z = 0;
  for (let c = 0; c < 10; c++) { p[c] = Math.exp(p[c] - m); z += p[c]; }
  for (let c = 0; c < 10; c++) p[c] /= z;
}

function predictGrid(net, g) {
  const h = new Float32Array(HID), p = new Float32Array(10);
  const sum = Array.from({ length: H(g) }, () => Array.from({ length: W(g) }, () => new Float32Array(10)));
  for (const [fwd, back] of D4) {
    const t = fwd(g);
    const probs = t.map((r, y) => r.map((_, x) => { forward(net, active(t, y, x), h, p); return Float32Array.from(p); }));
    // map each cell's distribution back to the original orientation via an index grid
    const index = t.map((r, y) => r.map((_, x) => y * W(t) + x));
    const backIdx = back(index);
    for (let y = 0; y < H(g); y++) for (let x = 0; x < W(g); x++) {
      const k = backIdx[y][x], ty = Math.floor(k / W(t)), tx = k % W(t);
      const q = probs[ty][tx];
      for (let c = 0; c < 10; c++) sum[y][x][c] += q[c];
    }
  }
  return sum.map((r) => r.map((q) => { let b = 0; for (let c = 1; c < 10; c++) if (q[c] > q[b]) b = c; return b; }));
}

// Two variants: rules about specific colours (orientations only), then colour-agnostic rules
// (orientations and relabellings). The first that reproduces every training pair is kept.
// If a test input holds colours no training input has, only a colour-agnostic rule can answer,
// so that variant goes first (this reads the test inputs, never their outputs).
export function learnModel(task, opts = {}) {
  const seen = new Set(task.train.flatMap((p) => p.input.flat()));
  const unseen = task.test.some((q) => q.input.flat().some((v) => !seen.has(v)));
  // a colour-specific rule cannot answer colours it never saw
  const order = unseen ? [true] : [false, true];
  for (const recolour of order) {
    // Leave one pair out: a rule, unlike memorisation, must predict a pair it never trained on.
    if (task.train.length >= 2) {
      const held = task.train[task.train.length - 1];
      const v = fitModel({ train: task.train.slice(0, -1), test: [{ input: held.input }] }, { ...opts, recolour });
      if (!v) continue;
      const guess = v.fn(held.input);
      if (!guess || !same(guess, held.output)) continue;
    }
    const m = fitModel(task, { ...opts, recolour });
    if (m) return m;
  }
  return null;
}

function fitModel(task, { steps = 2000, batch = 128, lr = 0.02, seconds = 12, seed = 1, recolour = false } = {}) {
  if (!task.train.every((p) => H(p.input) === H(p.output) && W(p.input) === W(p.output))) return null;
  if (task.train.every((p) => same(p.input, p.output))) return null;
  const cells = task.train.reduce((t, p) => t + H(p.input) * W(p.input), 0);
  if (cells > 4000) return null;
  const rand = rng(seed * 7919 + cells);
  const net = createNet(rand);
  const mW1 = new Float32Array(net.W1.length), vW1 = new Float32Array(net.W1.length);
  const mW2 = new Float32Array(net.W2.length), vW2 = new Float32Array(net.W2.length);
  const mb1 = new Float32Array(HID), vb1 = new Float32Array(HID), mb2 = new Float32Array(10), vb2 = new Float32Array(10);
  const h = new Float32Array(HID), p = new Float32Array(10);
  const fits = () => task.train.every((pr) => same(predictGrid(net, pr.input), pr.output));
  const t0 = Date.now();
  let t = 0, solved = false;
  for (let s = 0; s < steps && Date.now() - t0 < seconds * 1000; s++) {
    // one augmented view of every training pair: same orientation and relabelling for input and output
    const k = Math.floor(rand() * 8);
    const bgs = task.train.map((pr) => background(pr.input));
    const keepBg = bgs.every((b) => b === bgs[0]) ? bgs[0] : null;
    let perm = recolour ? randomPerm(rand, false) : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    if (recolour && keepBg !== null) { const j = perm.indexOf(keepBg); [perm[j], perm[keepBg]] = [perm[keepBg], perm[j]]; }
    const views = task.train.map((pr) => ({ input: permuteColours(D4[k][0](pr.input), perm), output: permuteColours(D4[k][0](pr.output), perm) }));
    const gW1 = new Float32Array(net.W1.length), gW2 = new Float32Array(net.W2.length), gb1 = new Float32Array(HID), gb2 = new Float32Array(10);
    for (let b = 0; b < batch; b++) {
      const v = views[Math.floor(rand() * views.length)];
      const y = Math.floor(rand() * H(v.input)), x = Math.floor(rand() * W(v.input));
      const idx = active(v.input, y, x);
      forward(net, idx, h, p);
      const target = v.output[y][x];
      const dh = new Float32Array(HID);
      for (let c = 0; c < 10; c++) {
        const d = (p[c] - (c === target ? 1 : 0)) / batch;
        gb2[c] += d;
        for (let j = 0; j < HID; j++) { gW2[c * HID + j] += d * h[j]; dh[j] += d * net.W2[c * HID + j]; }
      }
      for (let j = 0; j < HID; j++) {
        const d = dh[j] * (1 - h[j] * h[j]);
        gb1[j] += d;
        const row = j * IN;
        for (const i of idx) gW1[row + i] += d;
      }
    }
    t++;
    const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t;
    const adam = (P, G, M, V) => { for (let i = 0; i < P.length; i++) { const gi = G[i]; if (gi === 0 && M[i] === 0) continue; M[i] = 0.9 * M[i] + 0.1 * gi; V[i] = 0.999 * V[i] + 0.001 * gi * gi; P[i] -= lr * (M[i] / c1) / (Math.sqrt(V[i] / c2) + 1e-8); } };
    adam(net.W1, gW1, mW1, vW1); adam(net.b1, gb1, mb1, vb1); adam(net.W2, gW2, mW2, vW2); adam(net.b2, gb2, mb2, vb2);
    if (s % 50 === 49 && fits()) { solved = true; break; }
  }
  if (!solved && !fits()) return null;
  const fn = (g) => (g.length && g[0].length && g.length <= 30 && g[0].length <= 30 ? predictGrid(net, g) : null);
  return { name: `model:mlp${recolour ? ':recolour' : ''}`, fn };
}

export { invertPerm };
