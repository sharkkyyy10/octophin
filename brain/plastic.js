// plastic.js — evolved local plasticity for Octophin's arms (Phase 4, learning to learn).
// Pure JavaScript, zero dependencies.
//
// Besides backprop, each arm's output weights W2[v][j] follow a local rule with evolved
// per-arm parameters (eta, A, B, C, D):
//     dW2[v][j] = eta * (A * pre_j * post_v + B * pre_j + C * post_v + D)
// where pre_j is the arm's hidden activation and post_v = onehot(y)_v - p_v is the output's
// teaching signal. Rule values are clamped to safe ranges and each update's size is clipped,
// so no rule can make weights explode or go non-finite.
import * as B from './brain.js';

export const RULE_BOUNDS = { eta: [0, 0.5], A: [-2, 2], B: [-1, 1], C: [-1, 1], D: [-0.1, 0.1] };
export const MAX_UPDATE_NORM = 1.0;
export const NEUTRAL_RULE = { eta: 0, A: 0, B: 0, C: 0, D: 0 };

export function clampRule(r) {
  const out = {};
  for (const [k, [lo, hi]] of Object.entries(RULE_BOUNDS)) {
    const v = Number(r?.[k]);
    out[k] = Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : 0;
  }
  return out;
}

export function mutateRule(r, rand, sigma = 0.1) {
  const g = () => { const u = Math.max(rand(), 1e-12), v = rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const out = {};
  for (const [k, [lo, hi]] of Object.entries(RULE_BOUNDS)) out[k] = r[k] + g() * sigma * (hi - lo) * 0.25;
  return clampRule(out);
}

// One plasticity step on every arm, averaged over the batch. rules[a] belongs to arm a.
export function hebbianStep(brain, rules, batchTok, batchPos, scratch = null) {
  const { V, H, A } = brain.cfg;
  const L = B.layout(brain.cfg), S = scratch || B.makeScratch(brain.cfg), P = brain.params;
  const dW = rules.map(() => new Float32Array(V * H));
  for (let ex = 0; ex < batchPos.length; ex++) {
    const tokens = batchTok[ex], pos = batchPos[ex], y = tokens[pos];
    B.forwardInto(brain, L, tokens, pos, S);
    for (let a = 0; a < A; a++) {
      const r = rules[a];
      if (!r || r.eta === 0) continue;
      for (let v = 0; v < V; v++) {
        const post = (v === y ? 1 : 0) - S.p[v];
        const row = v * H;
        for (let j = 0; j < H; j++) {
          const pre = S.h[a * H + j];
          dW[a][row + j] += r.A * pre * post + r.B * pre + r.C * post + r.D;
        }
      }
    }
  }
  const inv = 1 / batchPos.length;
  for (let a = 0; a < A; a++) {
    const r = rules[a];
    if (!r || r.eta === 0) continue;
    let norm = 0;
    for (let i = 0; i < dW[a].length; i++) { dW[a][i] *= r.eta * inv; norm += dW[a][i] * dW[a][i]; }
    norm = Math.sqrt(norm);
    const scale = norm > MAX_UPDATE_NORM ? MAX_UPDATE_NORM / norm : 1;
    if (!Number.isFinite(norm)) continue;
    const base = L.arms[a].W2;
    for (let i = 0; i < dW[a].length; i++) P[base + i] += dW[a][i] * scale;
  }
}

// A fresh "language": an order-1 Markov chain over `k` symbols with a few likely successors
// per symbol. Returns its text and its exact entropy rate in bits per character.
export function markovTask(seed, { k = 8, len = 20_000 } = {}) {
  const rand = B.rng(seed * 97 + 13);
  const letters = 'abcdefghijklmnopqrstuvwxyz'.split('');
  const alpha = [];
  while (alpha.length < k) { const c = letters[Math.floor(rand() * letters.length)]; if (!alpha.includes(c)) alpha.push(c); }
  const T = alpha.map(() => {
    const w = alpha.map(() => (rand() < 0.3 ? 1 + 4 * rand() : 0.05 * rand()));
    const s = w.reduce((x, y) => x + y, 0);
    return w.map((x) => x / s);
  });
  // stationary distribution by power iteration
  let pi = alpha.map(() => 1 / k);
  for (let it = 0; it < 500; it++) pi = alpha.map((_, j) => pi.reduce((t, p, i) => t + p * T[i][j], 0));
  const H = pi.reduce((t, p, i) => t - p * T[i].reduce((u, q) => u + (q > 0 ? q * Math.log2(q) : 0), 0), 0);
  let s = Math.floor(rand() * k), text = '';
  for (let i = 0; i < len; i++) {
    text += alpha[s];
    let r = rand(), n = k - 1;
    for (let j = 0; j < k; j++) { r -= T[s][j]; if (r <= 0) { n = j; break; } }
    s = n;
  }
  return { text, entropy: H, alpha };
}

// Steps a fresh small brain needs to learn `task` to within `margin` bits of its entropy
// rate, training with backprop plus the plasticity rules (null rules = backprop only).
export function stepsToLearn(rules, task, opts = {}) {
  return learnTask(rules, task, opts).steps;
}

// Like stepsToLearn, starting from `init` (inherited weights) when given; returns the trained brain too.
export function learnTask(rules, task, { cfg = { V: 96, n: 4, d: 8, H: 32, A: 2 }, init = null, lr = 1e-3, batch = 16, maxSteps = 800, every = 20, margin = 0.3, seed = 1 } = {}) {
  const brain = init ? B.cloneBrain(init) : B.createBrain(cfg, seed);
  cfg = brain.cfg;
  const tr = new B.Trainer(brain, { lr });
  const tokens = B.encode(task.text);
  const rand = B.rng(seed * 7 + 3);
  const evalPos = Array.from({ length: 300 }, (_, i) => tokens.length - 1 - i * 7);
  const S = B.makeScratch(cfg);
  const limit = Math.floor(tokens.length * 0.8);
  for (let s = 1; s <= maxSteps; s++) {
    const toks = [], poss = [];
    for (let i = 0; i < batch; i++) { toks.push(tokens); poss.push(cfg.n + Math.floor(rand() * (limit - cfg.n))); }
    tr.step(toks, poss);
    if (rules) hebbianStep(brain, rules, toks, poss, S);
    if (s % every === 0) {
      const bpc = B.evaluate(brain, tokens, evalPos) / Math.LN2;
      if (!Number.isFinite(bpc)) return { steps: maxSteps, brain };
      if (bpc <= task.entropy + margin) return { steps: s, brain };
    }
  }
  return { steps: maxSteps, brain };
}
