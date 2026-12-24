// vm.js — the genome machine. Octophin's architecture as data: a genome is a short program over
// vector registers, run by this small, frozen interpreter. Evolution rewrites the program; its
// weights learn by backpropagation through whatever program it currently is.
//
// The glass is built in: a genome is plain data (numbers), every register and weight-block index
// is taken modulo its bounds, every run has a gas limit on executed instructions, and the machine
// has no access to anything outside its own arrays (no eval, network, DOM or files). A mutant can
// be useless, but it cannot escape and cannot hang.
//
// Registers: S slots of D numbers. Slots 0..K-1 receive the embeddings of the last K characters;
// slot S-1 is read as the output and mapped to the V next-character logits.
// Instructions [op, dst, a, b, w]:
//   1 MATVEC   r[dst] = W[w] r[a] + bias[w]        2 ADD      r[dst] = r[a] + r[b]
//   3 MUL      r[dst] = r[a] * r[b]                 4 TANH     r[dst] = tanh(r[a])
//   5 SIGMOID  r[dst] = sigmoid(r[a])               6 COPY     r[dst] = r[a]
//   7 LOOP     repeat the next a instructions b times (nested loops allowed, gas-limited)
//   8 FASTREAD r[dst] = M r[a]                      9 FASTWRITE M = 0.9 M + 0.1 tanh(r[b]) tanh(r[a])^T
// M is a D x D fast-weight memory that the genome rewrites while it reads a text: learning
// inside thinking. Gradients flow through reads; the memory itself is treated as given (the
// dependence of earlier writes on the weights is not differentiated: truncated, like fast-weight
// models trained without backpropagation through time).
import { rng, encode } from './brain.js';

export const OPS = { MATVEC: 1, ADD: 2, MUL: 3, TANH: 4, SIGMOID: 5, COPY: 6, LOOP: 7, FASTREAD: 8, FASTWRITE: 9 };
export const V = 96;
export const GAS = 4000;
export const MAX_PROG = 64;

export function normalise(g) {
  g = g && typeof g === 'object' ? g : {};
  const D = Math.max(4, Math.min(128, g.D | 0)), K = Math.max(1, Math.min(8, g.K | 0)), S = Math.max(K + 1, Math.min(16, g.S | 0));
  const blocks = Math.max(1, Math.min(32, g.blocks | 0));
  const raw = Array.isArray(g.prog) ? g.prog : [];
  const prog = raw.filter((ins) => Array.isArray(ins)).slice(0, MAX_PROG).map((ins) => {
    // missing or junk fields become 0, so every instruction has five integers
    const [op, dst, a, b, w] = [0, 1, 2, 3, 4].map((i) => Math.abs(Number(ins[i]) | 0));
    // idempotent: an already valid genome comes back unchanged
    const m = S - K;
    return [1 + ((op - 1) % 9 + 9) % 9, K + ((((dst - K) % m) + m) % m), a % S, b % S, w % blocks];
  });
  return { D, K, S, blocks, prog };
}

export function layout(g) {
  const { D, blocks } = g;
  const E = 0, Wb = E + V * D, Bb = Wb + blocks * D * D, Wout = Bb + blocks * D, bout = Wout + V * D;
  return { E, Wb, Bb, Wout, bout, size: bout + V };
}

export function createGenomeBrain(genome, seed = 1) {
  const g = normalise(genome), L = layout(g), P = new Float32Array(L.size), r = rng(seed);
  const gauss = () => { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  for (let i = L.E; i < L.Wb; i++) P[i] = gauss() * 0.5;
  for (let i = L.Wb; i < L.Bb; i++) P[i] = gauss() / Math.sqrt(g.D);
  for (let i = L.Wout; i < L.bout; i++) P[i] = gauss() * 0.3 / Math.sqrt(g.D);
  return { genome: g, params: P };
}

// A child genome starting from its parent's trained weights (weight inheritance): embeddings,
// output layer and every weight block the two share are copied; new blocks keep their fresh
// initialisation. Learning then accumulates down a lineage instead of restarting per candidate.
export function inheritParams(childGenome, parentBrain, seed = 1) {
  const child = createGenomeBrain(childGenome, seed), pg = parentBrain.genome, cg = child.genome;
  if (pg.D !== cg.D) return child;
  const Lp = layout(pg), Lc = layout(cg), P = child.params, Q = parentBrain.params, D = cg.D;
  P.set(Q.subarray(Lp.E, Lp.Wb), Lc.E);
  const shared = Math.min(pg.blocks, cg.blocks);
  P.set(Q.subarray(Lp.Wb, Lp.Wb + shared * D * D), Lc.Wb);
  P.set(Q.subarray(Lp.Bb, Lp.Bb + shared * D), Lc.Bb);
  P.set(Q.subarray(Lp.Wout, Lp.size), Lc.Wout);
  return child;
}

// Expand loops into a flat list of instruction indices, within the gas limit. Every step costs
// gas, loop headers and empty bodies included (so nested empty loops cannot run unbounded), and
// the D x D instructions cost in proportion to their size (so wide genomes cannot hog memory).
export function schedule(prog, gas = GAS, D = 32) {
  const out = [];
  let spent = 0;
  const heavy = Math.max(1, Math.ceil((D * D) / 1024));
  const cost = (op) => (op === OPS.MATVEC || op === OPS.FASTREAD || op === OPS.FASTWRITE ? heavy : 1);
  const run = (start, end) => {
    for (let i = start; i < end && spent < gas; i++) {
      const ins = prog[i];
      spent++; // every instruction visit costs, loops included
      if (ins[0] === OPS.LOOP) {
        const body = Math.max(0, Math.min(ins[2] | 0, end - i - 1)), reps = 1 + (Math.abs(ins[3] | 0) % 4);
        for (let k = 0; k < reps && spent < gas; k++) { spent++; run(i + 1, i + 1 + body); }
        i += body;
      } else { spent += cost(ins[0]) - 1; out.push(i); }
    }
  };
  run(0, prog.length);
  return out;
}

// One forward pass for one position, recording a tape for backpropagation.
function forward(brain, L, tokens, pos, M, sched) {
  const { D, K, S, prog } = brain.genome, P = brain.params;
  const nodes = []; // { v: Float32Array, op, ins, a, b }
  const slot = new Array(S).fill(-1);
  const zero = () => new Float32Array(D);
  for (let k = 0; k < K; k++) {
    const raw = pos - 1 - k >= 0 ? tokens[pos - 1 - k] : 1;
    const t = Number.isInteger(raw) && raw >= 0 && raw < V ? raw : 1; // out-of-range tokens read as a space
    nodes.push({ v: Float32Array.from(P.subarray(L.E + t * D, L.E + (t + 1) * D)), op: 0, tok: t });
    slot[k] = nodes.length - 1;
  }
  const val = (s) => (slot[s] >= 0 ? nodes[slot[s]].v : zero());
  for (const i of sched) {
    const [op, dst, a, b, w] = prog[i];
    const x = val(a), y = val(b), o = zero();
    if (op === OPS.MATVEC) {
      const W = L.Wb + w * D * D, bias = L.Bb + w * D;
      for (let r = 0; r < D; r++) { let s = P[bias + r]; for (let c = 0; c < D; c++) s += P[W + r * D + c] * x[c]; o[r] = s; }
    } else if (op === OPS.ADD) for (let r = 0; r < D; r++) o[r] = x[r] + y[r];
    else if (op === OPS.MUL) for (let r = 0; r < D; r++) o[r] = x[r] * y[r];
    else if (op === OPS.TANH) for (let r = 0; r < D; r++) o[r] = Math.tanh(x[r]);
    else if (op === OPS.SIGMOID) for (let r = 0; r < D; r++) o[r] = 1 / (1 + Math.exp(-x[r]));
    else if (op === OPS.COPY) o.set(x);
    else if (op === OPS.FASTREAD) for (let r = 0; r < D; r++) { let s = 0; for (let c = 0; c < D; c++) s += M[r * D + c] * x[c]; o[r] = s; }
    else if (op === OPS.FASTWRITE) {
      for (let r = 0; r < D; r++) for (let c = 0; c < D; c++) M[r * D + c] = 0.9 * M[r * D + c] + 0.1 * Math.tanh(y[r]) * Math.tanh(x[c]);
      continue; // writes memory, not a register
    }
    nodes.push({ v: o, op, w, a: slot[a], b: slot[b], M: op === OPS.FASTREAD ? Float32Array.from(M) : null });
    slot[dst] = nodes.length - 1;
  }
  const out = slot[S - 1] >= 0 ? nodes[slot[S - 1]].v : zero();
  const logits = new Float32Array(V);
  let m = -Infinity;
  for (let v = 0; v < V; v++) { let s = P[L.bout + v]; for (let c = 0; c < D; c++) s += P[L.Wout + v * D + c] * out[c]; logits[v] = s; if (s > m) m = s; }
  let z = 0;
  for (let v = 0; v < V; v++) { logits[v] = Math.exp(logits[v] - m); z += logits[v]; }
  for (let v = 0; v < V; v++) logits[v] /= z;
  return { nodes, outNode: slot[S - 1], out, p: logits };
}

function backward(brain, L, f, y, G, scale) {
  const { D } = brain.genome, P = brain.params;
  const grads = f.nodes.map((n) => new Float32Array(n.v.length));
  const dOut = new Float32Array(D);
  for (let v = 0; v < V; v++) {
    const d = (f.p[v] - (v === y ? 1 : 0)) * scale;
    G[L.bout + v] += d;
    for (let c = 0; c < D; c++) { G[L.Wout + v * D + c] += d * f.out[c]; dOut[c] += d * P[L.Wout + v * D + c]; }
  }
  if (f.outNode >= 0) for (let c = 0; c < D; c++) grads[f.outNode][c] += dOut[c];
  for (let n = f.nodes.length - 1; n >= 0; n--) {
    const node = f.nodes[n], g = grads[n];
    const ga = node.a >= 0 ? grads[node.a] : null, gb = node.b >= 0 ? grads[node.b] : null;
    const xa = node.a >= 0 ? f.nodes[node.a].v : null, xb = node.b >= 0 ? f.nodes[node.b].v : null;
    switch (node.op) {
      case 0: for (let c = 0; c < D; c++) G[L.E + node.tok * D + c] += g[c]; break;
      case OPS.MATVEC: {
        const W = L.Wb + node.w * D * D, bias = L.Bb + node.w * D;
        for (let r = 0; r < D; r++) {
          if (g[r] === 0) continue;
          G[bias + r] += g[r];
          for (let c = 0; c < D; c++) { if (xa) G[W + r * D + c] += g[r] * xa[c]; if (ga) ga[c] += g[r] * P[W + r * D + c]; }
        }
        break;
      }
      case OPS.ADD: for (let c = 0; c < D; c++) { if (ga) ga[c] += g[c]; if (gb) gb[c] += g[c]; } break;
      case OPS.MUL: for (let c = 0; c < D; c++) { if (ga) ga[c] += g[c] * (xb ? xb[c] : 0); if (gb) gb[c] += g[c] * (xa ? xa[c] : 0); } break;
      case OPS.TANH: if (ga) for (let c = 0; c < D; c++) ga[c] += g[c] * (1 - node.v[c] * node.v[c]); break;
      case OPS.SIGMOID: if (ga) for (let c = 0; c < D; c++) ga[c] += g[c] * node.v[c] * (1 - node.v[c]); break;
      case OPS.COPY: if (ga) for (let c = 0; c < D; c++) ga[c] += g[c]; break;
      case OPS.FASTREAD: if (ga) for (let c = 0; c < D; c++) { let s = 0; for (let r = 0; r < D; r++) s += node.M[r * D + c] * g[r]; ga[c] += s; } break;
      default: break;
    }
  }
}

// Train on windows of consecutive positions (the fast-weight memory starts empty each window).
export class GenomeTrainer {
  constructor(brain, { lr = 2e-3, clip = 1 } = {}) {
    this.brain = brain; this.lr = lr; this.clip = clip;
    this.L = layout(brain.genome);
    this.sched = schedule(brain.genome.prog, GAS, brain.genome.D);
    const n = brain.params.length;
    this.G = new Float32Array(n); this.m = new Float32Array(n); this.v = new Float32Array(n); this.t = 0;
  }
  step(tokens, starts, win = 8) {
    const { D } = this.brain.genome, G = this.G;
    G.fill(0);
    let loss = 0, count = 0;
    let total = 0;
    for (const s0 of starts) total += Math.max(0, Math.min(win, tokens.length - s0));
    if (total === 0) return 0;
    const scale = 1 / total; // the actual number of scored positions
    for (const s0 of starts) {
      const M = new Float32Array(D * D);
      for (let k = 0; k < win; k++) {
        const pos = s0 + k;
        if (pos >= tokens.length) break;
        const f = forward(this.brain, this.L, tokens, pos, M, this.sched);
        loss += -Math.log(f.p[tokens[pos]] + 1e-12); count++;
        backward(this.brain, this.L, f, tokens[pos], G, scale);
      }
    }
    let norm = 0;
    for (let i = 0; i < G.length; i++) norm += G[i] * G[i];
    if (!Number.isFinite(norm)) return Number.NaN; // never let a NaN gradient poison the weights
    const k = Math.sqrt(norm) > this.clip ? this.clip / Math.sqrt(norm) : 1;
    this.t++;
    const c1 = 1 - 0.9 ** this.t, c2 = 1 - 0.999 ** this.t, P = this.brain.params;
    for (let i = 0; i < P.length; i++) {
      const gi = G[i] * k;
      this.m[i] = 0.9 * this.m[i] + 0.1 * gi;
      this.v[i] = 0.999 * this.v[i] + 0.001 * gi * gi;
      P[i] -= this.lr * (this.m[i] / c1) / (Math.sqrt(this.v[i] / c2) + 1e-8);
    }
    return loss / Math.max(1, count);
  }
}

// Bits per character over windows of consecutive positions (memory reset per window).
export function evaluateGenome(brain, tokens, starts, win = 8) {
  const L = layout(brain.genome), sched = schedule(brain.genome.prog, GAS, brain.genome.D), { D } = brain.genome;
  let loss = 0, count = 0;
  for (const s0 of starts) {
    const M = new Float32Array(D * D);
    for (let k = 0; k < win && s0 + k < tokens.length; k++) {
      const f = forward(brain, L, tokens, s0 + k, M, sched);
      loss += -Math.log(f.p[tokens[s0 + k]] + 1e-12); count++;
    }
  }
  return loss / Math.max(1, count) / Math.LN2;
}

// Bits per character scored only at the given positions, the same positions any other model is
// scored on; before each one the genome reads the ctx - 1 preceding characters so its fast
// memory can work (memory reset per position).
export function scoreAt(brain, tokens, positions, ctx = 8) {
  const L = layout(brain.genome), sched = schedule(brain.genome.prog, GAS, brain.genome.D), { D } = brain.genome;
  let loss = 0;
  for (const p of positions) {
    const M = new Float32Array(D * D);
    for (let q = Math.max(0, p - ctx + 1); q < p; q++) forward(brain, L, tokens, q, M, sched);
    loss += -Math.log(forward(brain, L, tokens, p, M, sched).p[tokens[p]] + 1e-12);
  }
  return loss / Math.max(1, positions.length) / Math.LN2;
}

// Read a prompt character by character (the fast memory keeps writing all the way), then emit
// the most likely character until `stop` or maxLen. Memory carries across the whole question, so
// a genome can answer questions longer than its K-character direct context.
export function decodeGreedy(brain, promptTokens, maxLen = 32, stop = 0) {
  const L = layout(brain.genome), sched = schedule(brain.genome.prog, GAS, brain.genome.D), { D } = brain.genome;
  const M = new Float32Array(D * D), toks = Array.from(promptTokens), out = [];
  for (let p = 1; p < toks.length; p++) forward(brain, L, toks, p, M, sched);
  for (let i = 0; i < maxLen; i++) {
    const { p } = forward(brain, L, toks, toks.length, M, sched);
    let best = 0;
    for (let v = 1; v < V; v++) if (p[v] > p[best]) best = v;
    if (best === stop) break;
    toks.push(best);
    out.push(best);
  }
  return out;
}

// A plain starting genome: three context characters mixed, one hidden layer, an output.
export function seedGenome(D = 32) {
  const { MATVEC, ADD, TANH } = OPS;
  return normalise({ D, K: 4, S: 8, blocks: 4, prog: [[MATVEC, 4, 0, 0, 0], [MATVEC, 5, 1, 0, 1], [ADD, 4, 4, 5, 0], [MATVEC, 5, 2, 0, 2], [ADD, 4, 4, 5, 0], [TANH, 6, 4, 0, 0], [MATVEC, 7, 6, 0, 3]] });
}

export { encode };
