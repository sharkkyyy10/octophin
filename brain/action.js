// action.js — Octophin's action head (Phase 2): a small tanh MLP beside the character head
// that maps what the creature sees in the grid world to 5 action logits. Trained by policy
// gradient (REINFORCE with a running baseline) on shaped rewards. Pure JavaScript.
//
// Optional episodic store: observation hash -> counts of the actions taken on the way to a
// success, mixed into the policy as  pi = (1 - m) * pi_net + m * pi_store,  m = n / (n + k) * mMax.
import { rng } from './brain.js';

export function createActionHead(obsSize, hidden = 64, actions = 5, seed = 1) {
  const r = rng(seed);
  const g = () => { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const P = new Float32Array(hidden * obsSize + hidden + actions * hidden + actions);
  const s1 = 1 / Math.sqrt(obsSize), s2 = 0.5 / Math.sqrt(hidden);
  for (let i = 0; i < hidden * obsSize; i++) P[i] = g() * s1;
  const w2 = hidden * obsSize + hidden;
  for (let i = 0; i < actions * hidden; i++) P[w2 + i] = g() * s2;
  return { obsSize, hidden, actions, params: P };
}

function offsets(h) {
  const W1 = 0, b1 = h.hidden * h.obsSize, W2 = b1 + h.hidden, b2 = W2 + h.actions * h.hidden;
  return { W1, b1, W2, b2 };
}

export function policy(h, obs, hid = new Float32Array(h.hidden), probs = new Float32Array(h.actions)) {
  const P = h.params, o = offsets(h);
  for (let j = 0; j < h.hidden; j++) {
    let s = P[o.b1 + j];
    const row = o.W1 + j * h.obsSize;
    for (let i = 0; i < h.obsSize; i++) if (obs[i] !== 0) s += P[row + i] * obs[i];
    hid[j] = Math.tanh(s);
  }
  let m = -Infinity;
  for (let a = 0; a < h.actions; a++) {
    let s = P[o.b2 + a];
    const row = o.W2 + a * h.hidden;
    for (let j = 0; j < h.hidden; j++) s += P[row + j] * hid[j];
    probs[a] = s;
    if (s > m) m = s;
  }
  let z = 0;
  for (let a = 0; a < h.actions; a++) { probs[a] = Math.exp(probs[a] - m); z += probs[a]; }
  for (let a = 0; a < h.actions; a++) probs[a] /= z;
  return { hid, probs };
}

export function obsKey(obs) {
  let k = 0x811c9dc5;
  for (let i = 0; i < obs.length; i++) if (obs[i] !== 0) { k ^= i + 1; k = Math.imul(k, 0x01000193) >>> 0; }
  return k;
}

export class ActionMemory {
  constructor(cap = 50_000, k = 4, mMax = 0.6) {
    this.cap = cap; this.k = k; this.mMax = mMax; this.map = new Map();
  }
  get size() { return this.map.size; }
  write(key, action) {
    let e = this.map.get(key);
    if (e) this.map.delete(key);
    else { if (this.map.size >= this.cap) this.map.delete(this.map.keys().next().value); e = { n: 0, c: new Float32Array(5) }; }
    e.n++; e.c[action]++;
    this.map.set(key, e);
  }
  mix(key, probs) {
    const e = this.map.get(key);
    if (!e) return probs;
    const m = (e.n / (e.n + this.k)) * this.mMax;
    const out = new Float32Array(probs.length);
    for (let a = 0; a < probs.length; a++) out[a] = (1 - m) * probs[a] + m * (e.c[a] / e.n);
    return out;
  }
}

// Accumulates REINFORCE gradients over an episode and applies Adam.
export class PolicyTrainer {
  constructor(h, { lr = 3e-3, entropy = 0.01 } = {}) {
    this.h = h; this.lr = lr; this.entropy = entropy;
    this.G = new Float32Array(h.params.length);
    this.m = new Float32Array(h.params.length);
    this.v = new Float32Array(h.params.length);
    this.t = 0;
  }
  // d(-adv * log pi(a) - entropy * H)/d params for one decision.
  accumulate(obs, hid, probs, action, adv) {
    const h = this.h, P = h.params, G = this.G, o = offsets(h);
    let H = 0;
    for (let b = 0; b < h.actions; b++) H -= probs[b] * Math.log(probs[b] + 1e-12);
    const dz = new Float32Array(h.actions);
    for (let b = 0; b < h.actions; b++) {
      const lp = Math.log(probs[b] + 1e-12);
      dz[b] = adv * (probs[b] - (b === action ? 1 : 0)) + this.entropy * probs[b] * (lp + H);
    }
    const dh = new Float32Array(h.hidden);
    for (let b = 0; b < h.actions; b++) {
      G[o.b2 + b] += dz[b];
      const row = o.W2 + b * h.hidden;
      for (let j = 0; j < h.hidden; j++) { G[row + j] += dz[b] * hid[j]; dh[j] += dz[b] * P[row + j]; }
    }
    for (let j = 0; j < h.hidden; j++) {
      const d = dh[j] * (1 - hid[j] * hid[j]);
      G[o.b1 + j] += d;
      const row = o.W1 + j * h.obsSize;
      for (let i = 0; i < h.obsSize; i++) if (obs[i] !== 0) G[row + i] += d * obs[i];
    }
  }
  apply(scale = 1) {
    const P = this.h.params, G = this.G;
    let norm = 0;
    for (let i = 0; i < G.length; i++) { G[i] *= scale; norm += G[i] * G[i]; }
    const clip = Math.sqrt(norm) > 1 ? 1 / Math.sqrt(norm) : 1;
    this.t++;
    const c1 = 1 - 0.9 ** this.t, c2 = 1 - 0.999 ** this.t;
    for (let i = 0; i < P.length; i++) {
      const g = G[i] * clip;
      this.m[i] = 0.9 * this.m[i] + 0.1 * g;
      this.v[i] = 0.999 * this.v[i] + 0.001 * g * g;
      P[i] -= this.lr * (this.m[i] / c1) / (Math.sqrt(this.v[i] / c2) + 1e-8);
      G[i] = 0;
    }
  }
}
