// brain.js — Octophin's brain (octopus arms + dolphin sleep).
// Pure JavaScript, zero dependencies. The SAME file runs in Node (CI) and in browsers.
//
// Octopus design: a character-level language model made of "arms" (expert networks).
// Every arm sees the same context and proposes next-character logits; a small gate
// (the central brain) decides how much to trust each arm. Arms can be trained
// independently (one per browser visitor) and new arms can be grown at any time
// without changing what the creature already knows (function-preserving growth).
//
// Dolphin design (see ci/sleep.mjs): a creature has two hemispheres, L and R.
// One is awake (learns by day), the other sleeps (consolidates by night), then they swap.

export const VOCAB = 96; // '\n' + printable ASCII 32..126

export function encode(text) {
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    out[i] = c === 10 ? 0 : c >= 32 && c <= 126 ? c - 31 : 1; // unknown -> space
  }
  return out;
}

export function decode(ids) {
  let s = '';
  for (const t of ids) s += t === 0 ? '\n' : String.fromCharCode(t + 31);
  return s;
}

// Small, fast, seedable PRNG (mulberry32).
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rand) {
  const u = Math.max(rand(), 1e-12), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export const DEFAULT_CFG = { V: VOCAB, n: 16, d: 16, H: 96, A: 3 };

// Flat parameter layout. Each arm is one contiguous slice, so an arm's update
// can be shipped around on its own.
export function layout(cfg) {
  const { V, n, d, H, A } = cfg;
  const C = n * d;
  let o = 0;
  const L = { C };
  L.E = o; o += V * d;          // embeddings [V][d]
  L.Wg = o; o += A * C;         // gate weights [A][C]
  L.bg = o; o += A;             // gate bias [A]
  L.arms = [];
  for (let a = 0; a < A; a++) {
    const arm = { start: o };
    arm.W1 = o; o += H * C;     // [H][C]
    arm.b1 = o; o += H;
    arm.W2 = o; o += V * H;     // [V][H]
    arm.b2 = o; o += V;
    arm.end = o;
    L.arms.push(arm);
  }
  L.size = o;
  return L;
}

function initArm(P, arm, cfg, C, rand) {
  const s1 = 1 / Math.sqrt(C), s2 = 0.5 / Math.sqrt(cfg.H);
  for (let i = arm.W1; i < arm.b1; i++) P[i] = gauss(rand) * s1;
  for (let i = arm.W2; i < arm.b2; i++) P[i] = gauss(rand) * s2;
}

export function createBrain(cfg = DEFAULT_CFG, seed = 1) {
  cfg = { ...cfg };
  const L = layout(cfg);
  const P = new Float32Array(L.size);
  const rand = rng(seed);
  for (let i = L.E; i < L.E + cfg.V * cfg.d; i++) P[i] = gauss(rand) * 0.5;
  for (const arm of L.arms) initArm(P, arm, cfg, L.C, rand);
  // gate starts at zero: every arm trusted equally
  return { cfg, params: P };
}

export function cloneBrain(b) {
  return { cfg: { ...b.cfg }, params: new Float32Array(b.params) };
}

export function paramCount(b) { return b.params.length; }

// ---------------------------------------------------------------- forward

export function makeScratch(cfg) {
  const C = cfg.n * cfg.d;
  return {
    x: new Float32Array(C),
    z: new Float32Array(cfg.A), g: new Float32Array(cfg.A),
    h: new Float32Array(cfg.A * cfg.H),
    o: new Float32Array(cfg.A * cfg.V),
    p: new Float32Array(cfg.V),
    dl: new Float32Array(cfg.V), dg: new Float32Array(cfg.A),
    dh: new Float32Array(cfg.H), dx: new Float32Array(C),
  };
}

function softmaxInPlace(src, dst, len) {
  let m = -Infinity;
  for (let i = 0; i < len; i++) if (src[i] > m) m = src[i];
  let s = 0;
  for (let i = 0; i < len; i++) { const e = Math.exp(src[i] - m); dst[i] = e; s += e; }
  for (let i = 0; i < len; i++) dst[i] /= s;
}

// Predicts tokens[pos] from tokens[pos-n .. pos-1]. Result probabilities land in S.p.
export function forwardInto(b, L, tokens, pos, S) {
  const { V, n, d, H, A } = b.cfg, C = L.C, P = b.params;
  const { x, z, g, h, o, p } = S;
  for (let i = 0; i < n; i++) {
    const t = tokens[pos - n + i], src = L.E + t * d, dst = i * d;
    for (let k = 0; k < d; k++) x[dst + k] = P[src + k];
  }
  for (let a = 0; a < A; a++) {
    let s = P[L.bg + a];
    const row = L.Wg + a * C;
    for (let c = 0; c < C; c++) s += P[row + c] * x[c];
    z[a] = s;
  }
  softmaxInPlace(z, g, A);
  for (let a = 0; a < A; a++) {
    const arm = L.arms[a], ho = a * H, oo = a * V;
    for (let j = 0; j < H; j++) {
      let s = P[arm.b1 + j];
      const row = arm.W1 + j * C;
      for (let c = 0; c < C; c++) s += P[row + c] * x[c];
      h[ho + j] = Math.tanh(s);
    }
    for (let v = 0; v < V; v++) {
      let s = P[arm.b2 + v];
      const row = arm.W2 + v * H;
      for (let j = 0; j < H; j++) s += P[row + j] * h[ho + j];
      o[oo + v] = s;
    }
  }
  // mixture of arm logits, weighted by the gate
  const logits = S.dl; // reuse as temp
  for (let v = 0; v < V; v++) {
    let s = 0;
    for (let a = 0; a < A; a++) s += g[a] * o[a * V + v];
    logits[v] = s;
  }
  softmaxInPlace(logits, p, V);
  return p;
}

// ---------------------------------------------------------------- training

// train: { embed: bool, gate: bool, arms: null (all) | [indices] }
export class Trainer {
  constructor(brain, { lr = 2e-3, train = {}, clip = 1.0, wd = 0 } = {}) {
    this.brain = brain;
    this.L = layout(brain.cfg);
    this.S = makeScratch(brain.cfg);
    this.lr = lr; this.clip = clip; this.wd = wd;
    const A = brain.cfg.A;
    this.trainEmbed = train.embed !== false;
    this.trainGate = train.gate !== false;
    this.armMask = new Uint8Array(A);
    for (let a = 0; a < A; a++) this.armMask[a] = train.arms ? (train.arms.includes(a) ? 1 : 0) : 1;
    const L = this.L, ranges = [];
    if (this.trainEmbed) ranges.push([L.E, L.E + brain.cfg.V * brain.cfg.d]);
    if (this.trainGate) ranges.push([L.Wg, L.bg + A]);
    for (let a = 0; a < A; a++) if (this.armMask[a]) ranges.push([L.arms[a].start, L.arms[a].end]);
    this.ranges = ranges;
    this.G = new Float32Array(L.size);
    this.m = new Float32Array(L.size);
    this.v = new Float32Array(L.size);
    this.t = 0;
    this.teacherCache = new Map();
  }

  // batchTok[i], batchPos[i]: example i predicts batchTok[i][batchPos[i]].
  // opts.teacher: another brain whose predictions are blended into the target (distillation).
  // opts.alpha: weight of the true next character vs the teacher (1 = no teacher).
  step(batchTok, batchPos, opts = {}) {
    const { teacher = null, alpha = 1 } = opts;
    const b = this.brain, { V, n, d, H, A } = b.cfg, L = this.L, C = L.C;
    const P = b.params, G = this.G, S = this.S;
    for (const [s, e] of this.ranges) G.fill(0, s, e);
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
      forwardInto(b, L, tokens, pos, S);
      const p = S.p;
      loss += -Math.log(p[y] + 1e-12);
      if (teacher) {
        const q = forwardInto(teacher, TL, tokens, pos, TS);
        for (let v = 0; v < V; v++) dl[v] = (p[v] - (1 - alpha) * q[v]) * inv;
        dl[y] -= alpha * inv;
      } else {
        for (let v = 0; v < V; v++) dl[v] = p[v] * inv;
        dl[y] -= inv;
      }
      const { x, g, h, o, dg, dh, dx } = S;
      if (needDx) dx.fill(0);
      for (let a = 0; a < A; a++) {
        const ga = g[a], oo = a * V, ho = a * H;
        if (gateGrad) {
          let s = 0;
          for (let v = 0; v < V; v++) s += o[oo + v] * dl[v];
          dg[a] = s;
        }
        const trainArm = this.armMask[a] === 1;
        if (!trainArm && !needDx) continue;
        const arm = L.arms[a];
        dh.fill(0);
        for (let v = 0; v < V; v++) {
          const dv = ga * dl[v];
          const row = arm.W2 + v * H;
          if (trainArm) {
            G[arm.b2 + v] += dv;
            for (let j = 0; j < H; j++) { dh[j] += P[row + j] * dv; G[row + j] += dv * h[ho + j]; }
          } else {
            for (let j = 0; j < H; j++) dh[j] += P[row + j] * dv;
          }
        }
        for (let j = 0; j < H; j++) {
          const hj = h[ho + j];
          const dp = dh[j] * (1 - hj * hj);
          if (dp === 0) continue;
          const row = arm.W1 + j * C;
          if (trainArm) {
            G[arm.b1 + j] += dp;
            if (needDx) for (let c = 0; c < C; c++) { G[row + c] += dp * x[c]; dx[c] += P[row + c] * dp; }
            else for (let c = 0; c < C; c++) G[row + c] += dp * x[c];
          } else {
            for (let c = 0; c < C; c++) dx[c] += P[row + c] * dp;
          }
        }
      }
      if (gateGrad) {
        let mean = 0;
        for (let a = 0; a < A; a++) mean += g[a] * dg[a];
        for (let a = 0; a < A; a++) {
          const dz = g[a] * (dg[a] - mean);
          const row = L.Wg + a * C;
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
          for (let k = 0; k < d; k++) G[dst + k] += dx[i * d + k];
        }
      }
    }
    this.applyAdam();
    return loss / B;
  }

  applyAdam() {
    const P = this.brain.params, G = this.G, m = this.m, v = this.v;
    let norm = 0;
    for (const [s, e] of this.ranges) for (let i = s; i < e; i++) norm += G[i] * G[i];
    norm = Math.sqrt(norm);
    const scale = norm > this.clip ? this.clip / norm : 1;
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    const lr = this.lr, wd = this.wd;
    for (const [s, e] of this.ranges) {
      for (let i = s; i < e; i++) {
        const gi = G[i] * scale;
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        P[i] -= lr * ((m[i] / c1) / (Math.sqrt(v[i] / c2) + eps) + wd * P[i]);
      }
    }
  }
}

// Mean cross-entropy (nats per character) over the given positions.
export function evaluate(b, tokens, positions) {
  const L = layout(b.cfg), S = makeScratch(b.cfg);
  let loss = 0;
  for (const pos of positions) loss += -Math.log(forwardInto(b, L, tokens, pos, S)[tokens[pos]] + 1e-12);
  return loss / positions.length;
}

// Average gate weight per arm: how much the central brain relies on each arm.
export function armUsage(b, tokens, positions) {
  const L = layout(b.cfg), S = makeScratch(b.cfg), use = new Float64Array(b.cfg.A);
  for (const pos of positions) {
    forwardInto(b, L, tokens, pos, S);
    for (let a = 0; a < b.cfg.A; a++) use[a] += S.g[a];
  }
  return Array.from(use, (u) => u / positions.length);
}

export function generate(b, prompt, length = 200, temperature = 0.8, rand = Math.random) {
  const n = b.cfg.n, L = layout(b.cfg), S = makeScratch(b.cfg);
  const ctx = Array.from(encode(' '.repeat(n) + prompt));
  const out = [];
  const buf = new Uint8Array(n + 1);
  const q = new Float32Array(b.cfg.V);
  for (let s = 0; s < length; s++) {
    for (let i = 0; i < n; i++) buf[i] = ctx[ctx.length - n + i];
    const p = forwardInto(b, L, buf, n, S);
    let z = 0;
    for (let v = 0; v < b.cfg.V; v++) { q[v] = Math.pow(p[v], 1 / temperature); z += q[v]; }
    let r = rand() * z, pick = b.cfg.V - 1;
    for (let v = 0; v < b.cfg.V; v++) { r -= q[v]; if (r <= 0) { pick = v; break; } }
    ctx.push(pick); out.push(pick);
  }
  return decode(out);
}

// ---------------------------------------------------------------- growth

// Grow a new arm by splitting arm k in two. The gate gives each half exactly
// half of k's old weight, so with noise = 0 the creature's predictions are
// unchanged at birth (to float rounding). Identical twins would receive identical gradients
// forever, so evolution passes a little noise (default 1e-3) to break the tie;
// predictions then change by a tiny, bounded amount (tested).
export function addArm(b, k, rand = Math.random, noise = 1e-3) {
  const old = b.cfg, Lo = layout(old), C = Lo.C;
  const cfg = { ...old, A: old.A + 1 };
  const Ln = layout(cfg);
  const P = new Float32Array(Ln.size), Po = b.params;
  P.set(Po.subarray(Lo.E, Lo.E + old.V * old.d), Ln.E);
  P.set(Po.subarray(Lo.Wg, Lo.Wg + old.A * C), Ln.Wg);
  P.set(Po.subarray(Lo.Wg + k * C, Lo.Wg + (k + 1) * C), Ln.Wg + old.A * C);
  P.set(Po.subarray(Lo.bg, Lo.bg + old.A), Ln.bg);
  P[Ln.bg + k] = Po[Lo.bg + k] - Math.LN2;
  P[Ln.bg + old.A] = Po[Lo.bg + k] - Math.LN2;
  for (let a = 0; a < old.A; a++) P.set(Po.subarray(Lo.arms[a].start, Lo.arms[a].end), Ln.arms[a].start);
  const src = Lo.arms[k], dst = Ln.arms[old.A];
  P.set(Po.subarray(src.start, src.end), dst.start);
  if (noise > 0) for (let i = dst.W1; i < dst.b1; i++) P[i] += gauss(rand) * noise;
  return { cfg, params: P };
}

// Widen every arm's hidden layer to H2 units without changing what the creature predicts:
// new units get small random input weights but zero output weights, so they add nothing until
// training gives them a use (function-preserving growth, as in Net2Net).
export function widenArms(b, H2, rand = Math.random, scale = 0.05) {
  const old = b.cfg;
  if (!Number.isInteger(H2) || H2 <= old.H) throw new Error(`widenArms: new hidden size ${H2} must exceed ${old.H}`);
  const Lo = layout(old), cfg = { ...old, H: H2 }, Ln = layout(cfg), C = Lo.C;
  const P = new Float32Array(Ln.size), Po = b.params;
  P.set(Po.subarray(Lo.E, Lo.bg + old.A), Ln.E); // embeddings and gate keep their layout
  for (let a = 0; a < old.A; a++) {
    const ao = Lo.arms[a], an = Ln.arms[a];
    P.set(Po.subarray(ao.W1, ao.b1), an.W1); // rows 0..H-1 of W1
    for (let i = an.W1 + old.H * C; i < an.b1; i++) P[i] = gauss(rand) * scale; // new rows
    P.set(Po.subarray(ao.b1, ao.W2), an.b1); // new biases stay 0
    for (let v = 0; v < old.V; v++) P.set(Po.subarray(ao.W2 + v * old.H, ao.W2 + (v + 1) * old.H), an.W2 + v * H2); // new columns stay 0
    P.set(Po.subarray(ao.b2, ao.end), an.b2);
  }
  return { cfg, params: P };
}

// ---------------------------------------------------------------- arm deltas (what browsers send)

export function armSlice(b, a) {
  const arm = layout(b.cfg).arms[a];
  return b.params.subarray(arm.start, arm.end);
}

export function quantizeDelta(after, before) {
  const len = after.length, delta = new Float32Array(len);
  let max = 0;
  for (let i = 0; i < len; i++) { delta[i] = after[i] - before[i]; const a = Math.abs(delta[i]); if (a > max) max = a; }
  const scale = max / 127 || 1e-12;
  const q = new Int8Array(len);
  for (let i = 0; i < len; i++) q[i] = Math.round(delta[i] / scale);
  return { scale, q };
}

export function dequantize(q, scale) {
  const out = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) out[i] = q[i] * scale;
  return out;
}

export function bytesToBase64(bytes) {
  const u8 = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (typeof Buffer !== 'undefined') return Buffer.from(u8).toString('base64');
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}

export function base64ToBytes(b64) {
  if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(b64, 'base64'));
  const s = atob(b64), out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

// ---------------------------------------------------------------- creature file format
// "OCTO" | u32 header length | JSON header | padding to 4 bytes | float32 params...

export function serializeCreature(creature) {
  const hemis = [];
  let off = 0;
  for (const name of Object.keys(creature.hemis)) {
    const b = creature.hemis[name];
    hemis.push({ name, cfg: b.cfg, offset: off, length: b.params.length });
    off += b.params.length;
  }
  const header = new TextEncoder().encode(JSON.stringify({ meta: creature.meta, hemis }));
  const headStart = 8, dataStart = Math.ceil((headStart + header.length) / 4) * 4;
  const buf = new ArrayBuffer(dataStart + off * 4);
  const u8 = new Uint8Array(buf);
  u8.set([79, 67, 84, 79]); // OCTO
  new DataView(buf).setUint32(4, header.length, true);
  u8.set(header, headStart);
  const f = new Float32Array(buf, dataStart);
  for (const h of hemis) f.set(creature.hemis[h.name].params, h.offset);
  return new Uint8Array(buf);
}

// Creature files reach CI jobs and every visitor's browser, so the reader trusts nothing:
// the header must describe exactly the bytes that follow, with sane sizes and names.
const MAX_HEADER = 1 << 20;
const MAX_FLOATS = 1 << 26;
const smallInt = (v, lo, hi) => Number.isInteger(v) && v >= lo && v <= hi;

function checkCfg(cfg) {
  if (!cfg || typeof cfg !== 'object') throw new Error('creature file: bad config');
  const ok = cfg.V === VOCAB && smallInt(cfg.n, 1, 64) && smallInt(cfg.d, 1, 64) && smallInt(cfg.H, 1, 1024) && smallInt(cfg.A, 1, 64);
  if (!ok) throw new Error('creature file: config out of range');
  return { V: cfg.V, n: cfg.n, d: cfg.d, H: cfg.H, A: cfg.A };
}

export function deserializeCreature(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (u8.length < 8 || String.fromCharCode(...u8.subarray(0, 4)) !== 'OCTO') throw new Error('not a creature file');
  const len = new DataView(u8.buffer, u8.byteOffset, 8).getUint32(4, true);
  if (len > MAX_HEADER || 8 + len > u8.length) throw new Error('creature file: header length outside the file');
  const head = JSON.parse(new TextDecoder().decode(u8.subarray(8, 8 + len)));
  const dataStart = Math.ceil((8 + len) / 4) * 4;
  const dataBytes = u8.length - dataStart;
  if (dataBytes < 0 || dataBytes % 4 !== 0) throw new Error('creature file: parameter data is misaligned');
  const total = dataBytes / 4;
  if (total > MAX_FLOATS) throw new Error('creature file: too large');
  if (!head || typeof head !== 'object' || !Array.isArray(head.hemis) || head.hemis.length < 1 || head.hemis.length > 4) {
    throw new Error('creature file: bad hemisphere list');
  }
  const aligned = new Uint8Array(dataBytes);
  aligned.set(u8.subarray(dataStart));
  const f = new Float32Array(aligned.buffer);
  const hemis = Object.create(null);
  for (const h of head.hemis) {
    if (!h || typeof h.name !== 'string' || !/^[A-Z]$/.test(h.name) || h.name in hemis) throw new Error('creature file: bad hemisphere name');
    const cfg = checkCfg(h.cfg);
    if (!smallInt(h.offset, 0, total) || !smallInt(h.length, 1, total) || h.offset + h.length > total) {
      throw new Error('creature file: hemisphere outside the parameter data');
    }
    if (h.length !== layout(cfg).size) throw new Error('creature file: parameter count does not match the config size');
    const params = new Float32Array(f.subarray(h.offset, h.offset + h.length));
    for (let i = 0; i < params.length; i++) if (!Number.isFinite(params[i])) throw new Error('creature file: non-finite parameter');
    hemis[h.name] = { cfg, params };
  }
  const meta = head.meta && typeof head.meta === 'object' && !Array.isArray(head.meta) ? head.meta : {};
  return { meta, hemis: { ...hemis } };
}
