// hippocampus.js — Octophin's episodic memory and weight protection (Phase 1, memory "v1").
// Pure JavaScript, zero dependencies; runs in Node and browsers like brain.js.
//
// Episodic store: for every lesson, a map from a hash of the last K characters to counts of
// the character that followed, capped at `cap` entries per lesson with least-recently-used
// eviction. Only training positions are ever written, never exam blocks.
//
// Mixing: the store's distribution joins the arms through a small gate,
//   p = (1 - m) * p_brain + m * p_store,   m = sigmoid(w0 + w1 * log(1 + n) + w2 * maxp)
// where n is how often the context was seen and maxp is the store's top probability.
// The three gate weights are fitted on training positions.
//
// Weight protection: a quadratic penalty  (lambda / 2) * sum_i F_i (theta_i - anchor_i)^2  on
// parameters important to earlier lessons, F being a diagonal Fisher estimate from replay
// batches (squared per-example gradients).
import * as B from './brain.js';

export const K = 6;
export const MAX_GATE = 0.999;
const V = B.VOCAB;

export function contextKey(tokens, pos, k = K) {
  // FNV-1a over the k tokens before pos, as an unsigned 32-bit integer.
  let h = 0x811c9dc5;
  for (let i = pos - k; i < pos; i++) {
    h ^= i >= 0 ? tokens[i] + 1 : 0;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

// One lesson's store. A Map keeps insertion order, so re-inserting on use gives LRU order:
// the first key is always the least recently used.
export class LessonStore {
  constructor(cap = 50_000) {
    if (!Number.isInteger(cap) || cap < 1) throw new Error('store cap must be a positive integer');
    this.cap = cap;
    this.map = new Map();
    this.evictions = 0;
  }
  get size() { return this.map.size; }
  write(key, next) {
    if (!Number.isInteger(next) || next < 0 || next >= V) return;
    let e = this.map.get(key);
    if (e) this.map.delete(key);
    else {
      if (this.map.size >= this.cap) {
        const oldest = this.map.keys().next().value;
        this.map.delete(oldest);
        this.evictions++;
      }
      e = { n: 0, counts: new Map() };
    }
    e.n++;
    e.counts.set(next, (e.counts.get(next) || 0) + 1);
    this.map.set(key, e);
  }
  read(key, touch = false) {
    const e = this.map.get(key);
    if (e && touch) { this.map.delete(key); this.map.set(key, e); }
    return e || null;
  }
}

export class Hippocampus {
  constructor({ cap = 50_000, k = K } = {}) {
    this.cap = cap;
    this.k = k;
    this.lessons = new Map();
    this.w = [-2, 0.8, 1.5]; // gate weights: bias, log(1+n), maxp
  }
  store(lesson) {
    if (!this.lessons.has(lesson)) this.lessons.set(lesson, new LessonStore(this.cap));
    return this.lessons.get(lesson);
  }
  remember(lesson, tokens, pos) {
    if (pos < this.k || pos >= tokens.length) return;
    this.store(lesson).write(contextKey(tokens, pos, this.k), tokens[pos]);
  }
  // The store's evidence for this context, pooled over every lesson (memory is not told
  // which lesson an exam comes from). Returns null when no lesson has seen the context.
  recall(tokens, pos) {
    const key = contextKey(tokens, pos, this.k);
    let n = 0;
    const counts = new Float64Array(V);
    for (const s of this.lessons.values()) {
      const e = s.read(key);
      if (!e) continue;
      n += e.n;
      for (const [t, c] of e.counts) counts[t] += c;
    }
    if (n === 0) return null;
    const p = new Float64Array(V);
    const smooth = 0.5 / V;
    let maxp = 0;
    for (let v = 0; v < V; v++) { p[v] = (counts[v] + smooth) / (n + 0.5); if (p[v] > maxp) maxp = p[v]; }
    return { n, p, maxp };
  }
  // Clamped so memory can never take over completely: the brain always keeps a share.
  gate(r) {
    const z = this.w[0] + this.w[1] * Math.log1p(r.n) + this.w[2] * r.maxp;
    const m = 1 / (1 + Math.exp(-z));
    return Number.isFinite(m) ? Math.min(MAX_GATE, Math.max(1 - MAX_GATE, m)) : 0.5;
  }
  // Fit the three gate weights on (training) positions by gradient descent on the mixed loss.
  fitGate(brain, samples, { steps = 200, lr = 0.05 } = {}) {
    const L = B.layout(brain.cfg), S = B.makeScratch(brain.cfg);
    const rows = [];
    for (const [tokens, pos] of samples) {
      const r = this.recall(tokens, pos);
      if (!r) continue;
      const pb = B.forwardInto(brain, L, tokens, pos, S)[tokens[pos]];
      rows.push({ pb, pm: r.p[tokens[pos]], f1: Math.log1p(r.n), f2: r.maxp });
    }
    if (rows.length === 0) return 0;
    for (let s = 0; s < steps; s++) {
      const g = [0, 0, 0];
      for (const x of rows) {
        const m = 1 / (1 + Math.exp(-(this.w[0] + this.w[1] * x.f1 + this.w[2] * x.f2)));
        const mix = (1 - m) * x.pb + m * x.pm + 1e-12;
        const dm = -(x.pm - x.pb) / mix; // d(-log mix)/dm
        const dz = dm * m * (1 - m);
        g[0] += dz; g[1] += dz * x.f1; g[2] += dz * x.f2;
      }
      for (let i = 0; i < 3; i++) this.w[i] -= (lr * g[i]) / rows.length;
    }
    return rows.length;
  }
}

// Mean bits per character with memory mixed in (memory = null gives the plain brain).
export function evaluateWithMemory(brain, memory, tokens, positions) {
  const L = B.layout(brain.cfg), S = B.makeScratch(brain.cfg);
  let loss = 0;
  for (const pos of positions) {
    const y = tokens[pos];
    let p = B.forwardInto(brain, L, tokens, pos, S)[y];
    if (memory) {
      const r = memory.recall(tokens, pos);
      if (r) { const m = memory.gate(r); p = (1 - m) * p + m * r.p[y]; }
    }
    loss += -Math.log(p + 1e-12);
  }
  return loss / positions.length / Math.LN2;
}

// Diagonal Fisher estimate: the mean squared per-example gradient over `samples`.
export function fisherDiagonal(brain, samples) {
  const probe = B.cloneBrain(brain);
  const tr = new B.Trainer(probe, { lr: 0, clip: 1e9 });
  const F = new Float32Array(probe.params.length);
  for (const [tokens, pos] of samples) {
    tr.step([tokens], [pos]);
    for (let i = 0; i < F.length; i++) F[i] += tr.G[i] * tr.G[i];
  }
  const inv = 1 / Math.max(1, samples.length);
  for (let i = 0; i < F.length; i++) F[i] *= inv;
  return F;
}

// A Trainer that pulls important parameters back towards their anchors.
export class ProtectedTrainer extends B.Trainer {
  constructor(brain, opts = {}) {
    super(brain, opts);
    this.anchors = []; // [{ theta: Float32Array, F: Float32Array }]
    this.lambda = opts.lambda ?? 0;
  }
  protect(F, theta = this.brain.params) {
    if (F.length !== this.brain.params.length) throw new Error('Fisher size does not match the brain');
    this.anchors.push({ F, theta: new Float32Array(theta) });
  }
  penalty() {
    let s = 0;
    const P = this.brain.params;
    for (const { F, theta } of this.anchors) for (let i = 0; i < P.length; i++) { const d = P[i] - theta[i]; s += F[i] * d * d; }
    return 0.5 * this.lambda * s;
  }
  applyAdam() {
    if (this.lambda > 0 && this.anchors.length) {
      const P = this.brain.params, G = this.G;
      for (const { F, theta } of this.anchors) {
        for (const [s, e] of this.ranges) for (let i = s; i < e; i++) G[i] += this.lambda * F[i] * (P[i] - theta[i]);
      }
    }
    super.applyAdam();
  }
}
