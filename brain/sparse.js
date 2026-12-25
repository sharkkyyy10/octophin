import { forwardInto, layout, makeScratch, Trainer } from './brain.js';

/**
 * Computes forward pass with top-k gating.
 * @param {Object} b - Brain object
 * @param {Object} L - Layout object
 * @param {Uint8Array} tokens - Input token sequence
 * @param {number} pos - Position to predict
 * @param {Object} S - Scratch object (must have x, z, g, h, o, p)
 * @param {number} k - Number of top arms to use
 * @returns {{ p: Float32Array, arms: number[], weights: Float32Array }}
 */
// Reusable buffers per scratch object, so the hot path allocates nothing.
function bufs(S, A, V) {
  if (!S._sparse || S._sparse.A !== A || S._sparse.V !== V) S._sparse = { A, V, order: new Int32Array(A), logits: new Float64Array(V) };
  return S._sparse;
}

export function forwardSparse(b, L, tokens, pos, S, k) {
  const { V, n, d, H, A } = b.cfg, C = L.C, P = b.params;
  const { x, z, g, h, o, p } = S;
  k = Math.max(1, Math.min(A, k | 0)); // k outside 1..A would read arms that do not exist
  const buf = bufs(S, A, V);

  // 1. Compute context x (same as forwardInto)
  for (let i = 0; i < n; i++) {
    const t = tokens[pos - n + i], src = L.E + t * d, dst = i * d;
    for (let q = 0; q < d; q++) x[dst + q] = P[src + q];
  }

  // 2. Compute gate scores z[a] = bg[a] + Wg[a] . x
  for (let a = 0; a < A; a++) {
    let s = P[L.bg + a];
    const row = L.Wg + a * C;
    for (let c = 0; c < C; c++) s += P[row + c] * x[c];
    z[a] = s;
  }

  // 3. Select top-k arms (ties: lower index first)
  // partial selection: k passes over the arms, highest score first, lower index on ties
  const order = buf.order;
  for (let a = 0; a < A; a++) order[a] = a;
  for (let i = 0; i < k; i++) {
    let best = i;
    for (let j = i + 1; j < A; j++) { const zj = z[order[j]], zb = z[order[best]]; if (zj > zb || (zj === zb && order[j] < order[best])) best = j; }
    const t = order[i]; order[i] = order[best]; order[best] = t;
  }
  const topK = Array.from(order.subarray(0, k));

  // 4. Compute softmax of z over ONLY those arms
  let maxZ = -Infinity;
  for (let a of topK) if (z[a] > maxZ) maxZ = z[a];
  let sumExp = 0;
  const weights = new Float32Array(k);
  for (let i = 0; i < k; i++) {
    const a = topK[i];
    const e = Math.exp(z[a] - maxZ);
    weights[i] = e;
    sumExp += e;
  }
  for (let i = 0; i < k; i++) weights[i] /= sumExp;
  // the full gate vector: chosen arms carry their weights, the rest are exactly zero
  g.fill(0);
  for (let i = 0; i < k; i++) g[topK[i]] = weights[i];

  // 5. Compute hidden h and logits o ONLY for those arms
  for (let i = 0; i < k; i++) {
    const a = topK[i];
    const arm = L.arms[a], ho = a * H, oo = a * V;
    // h = tanh(W1 x + b1)
    for (let j = 0; j < H; j++) {
      let s = P[arm.b1 + j];
      const row = arm.W1 + j * C;
      for (let c = 0; c < C; c++) s += P[row + c] * x[c];
      h[ho + j] = Math.tanh(s);
    }
    // o = W2 h + b2
    for (let v = 0; v < V; v++) {
      let s = P[arm.b2 + v];
      const row = arm.W2 + v * H;
      for (let j = 0; j < H; j++) s += P[row + j] * h[ho + j];
      o[oo + v] = s;
    }
  }

  // 6. Mix logits with weights: p = softmax(sum_a w_a * o_a)
  const logits = buf.logits;
  for (let v = 0; v < V; v++) {
    let s = 0;
    for (let i = 0; i < k; i++) s += weights[i] * o[topK[i] * V + v];
    logits[v] = s;
  }
  let maxLogit = -Infinity;
  for (let v = 0; v < V; v++) if (logits[v] > maxLogit) maxLogit = logits[v];
  let sumExpLogits = 0;
  for (let v = 0; v < V; v++) {
    const e = Math.exp(logits[v] - maxLogit);
    sumExpLogits += e;
    p[v] = e;
  }
  for (let v = 0; v < V; v++) p[v] /= sumExpLogits;

  return { p, arms: topK, weights };
}

/**
 * Evaluates mean cross-entropy loss using sparse gating.
 * @param {Object} b - Brain
 * @param {Uint8Array} tokens - Input sequence
 * @param {number[]} positions - Positions to predict
 * @param {number} k - Top-k
 * @returns {number} Mean loss in nats
 */
export function evaluateSparse(b, tokens, positions, k) {
  const L = layout(b.cfg), S = makeScratch(b.cfg);
  let loss = 0;
  for (const pos of positions) {
    const out = forwardSparse(b, L, tokens, pos, S, k);
    loss += -Math.log(out.p[tokens[pos]] + 1e-12);
  }
  return positions.length ? loss / positions.length : 0;
}

/**
 * SparseTrainer: the base Trainer's exact gradient, restricted to the top-k arms. Arms that are
 * not chosen for an example get no gradient from it; the gate softmax runs over the chosen arms.
 */
export class SparseTrainer extends Trainer {
  constructor(brain, opts = {}) {
    super(brain, opts);
    this.k = opts.k ?? 2;
  }

  step(batchTok, batchPos, opts = {}) {
    const { teacher = null, alpha = 1 } = opts;
    const b = this.brain, { V, n, d, H } = b.cfg, L = this.L, C = L.C;
    const P = b.params, G = this.G, S = this.S;
    for (const [s0, e0] of this.ranges) G.fill(0, s0, e0);
    const B = batchPos.length, inv = 1 / B;
    const needDx = this.trainEmbed, gateGrad = this.trainGate || needDx;
    let TL = null, TS = null;
    if (teacher) {
      if (!this.teacherCache.has(teacher)) this.teacherCache.set(teacher, { L: layout(teacher.cfg), S: makeScratch(teacher.cfg) });
      ({ L: TL, S: TS } = this.teacherCache.get(teacher));
    }
    let loss = 0;
    const dl = new Float32Array(V);
    for (let ex = 0; ex < B; ex++) {
      const tokens = batchTok[ex], pos = batchPos[ex], y = tokens[pos];
      const { p, arms, weights } = forwardSparse(b, L, tokens, pos, S, this.k);
      loss += -Math.log(p[y] + 1e-12);
      if (teacher) {
        const q = forwardInto(teacher, TL, tokens, pos, TS);
        for (let v = 0; v < V; v++) dl[v] = (p[v] - (1 - alpha) * q[v]) * inv;
        dl[y] -= alpha * inv;
      } else {
        for (let v = 0; v < V; v++) dl[v] = p[v] * inv;
        dl[y] -= inv;
      }
      const { x, h, o, dh, dx } = S;
      if (needDx) dx.fill(0);
      const K = arms.length, dg = new Float64Array(K);
      for (let i = 0; i < K; i++) {
        const a = arms[i], ga = weights[i], oo = a * V, ho = a * H;
        if (gateGrad) {
          let s0 = 0;
          for (let v = 0; v < V; v++) s0 += o[oo + v] * dl[v];
          dg[i] = s0;
        }
        const trainArm = this.armMask[a] === 1;
        if (!trainArm && !needDx) continue;
        const arm = L.arms[a];
        dh.fill(0);
        for (let v = 0; v < V; v++) {
          const dv = ga * dl[v], row = arm.W2 + v * H;
          if (trainArm) {
            G[arm.b2 + v] += dv;
            for (let j = 0; j < H; j++) { dh[j] += P[row + j] * dv; G[row + j] += dv * h[ho + j]; }
          } else for (let j = 0; j < H; j++) dh[j] += P[row + j] * dv;
        }
        for (let j = 0; j < H; j++) {
          const hj = h[ho + j], dp = dh[j] * (1 - hj * hj);
          if (dp === 0) continue;
          const row = arm.W1 + j * C;
          if (trainArm) {
            G[arm.b1 + j] += dp;
            if (needDx) for (let c = 0; c < C; c++) { G[row + c] += dp * x[c]; dx[c] += P[row + c] * dp; }
            else for (let c = 0; c < C; c++) G[row + c] += dp * x[c];
          } else for (let c = 0; c < C; c++) dx[c] += P[row + c] * dp;
        }
      }
      if (gateGrad) {
        let mean = 0;
        for (let i = 0; i < K; i++) mean += weights[i] * dg[i];
        for (let i = 0; i < K; i++) {
          const a = arms[i], dz = weights[i] * (dg[i] - mean), row = L.Wg + a * C;
          if (this.trainGate) {
            G[L.bg + a] += dz;
            for (let c = 0; c < C; c++) G[row + c] += dz * x[c];
          }
          if (needDx) for (let c = 0; c < C; c++) dx[c] += P[row + c] * dz;
        }
      }
      if (needDx) {
        for (let i = 0; i < n; i++) {
          const t = tokens[pos - n + i], dst = L.E + t * d;
          for (let q = 0; q < d; q++) G[dst + q] += dx[i * d + q];
        }
      }
    }
    this.applyAdam();
    return loss / B;
  }
}
