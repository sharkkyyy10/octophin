// Sparse gating: only the top-k arms (by gate score) are computed for each character, with the gate
// renormalised over them, so a creature with many arms costs about k arms per step.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../brain/brain.js';
import { forwardSparse, SparseTrainer, evaluateSparse } from '../brain/sparse.js';

const cfg = { V: 96, n: 4, d: 3, H: 5, A: 4 };
const text = B.encode('hello world, the octopus dreams of dolphins and sleeps.');
const pos = [6, 10, 20, 30, 40];

function gated(seed) {
  const b = B.createBrain(cfg, seed), L = B.layout(cfg), r = B.rng(seed + 9);
  for (let i = L.Wg; i < L.bg + cfg.A; i++) b.params[i] = (r() - 0.5) * 3;
  return b;
}

test('with k equal to every arm, sparse gating is exactly the dense brain', () => {
  const b = gated(2), L = B.layout(cfg), S1 = B.makeScratch(cfg), S2 = B.makeScratch(cfg);
  for (const p of pos) {
    const dense = Float32Array.from(B.forwardInto(b, L, text, p, S1));
    const sparse = forwardSparse(b, L, text, p, S2, cfg.A);
    for (let v = 0; v < cfg.V; v++) assert.ok(Math.abs(dense[v] - sparse.p[v]) < 1e-6);
  }
  assert.ok(Math.abs(evaluateSparse(b, text, pos, cfg.A) - B.evaluate(b, text, pos)) < 1e-6);
});

test('only the top-k arms are used, and their gate weights sum to one', () => {
  const b = gated(3), L = B.layout(cfg), S = B.makeScratch(cfg);
  for (const p of pos) {
    const out = forwardSparse(b, L, text, p, S, 2);
    assert.equal(out.arms.length, 2);
    assert.ok(Math.abs(out.weights.reduce((t, w) => t + w, 0) - 1) < 1e-6);
    // the chosen arms are the two with the highest gate scores
    const z = Array.from({ length: cfg.A }, (_, a) => { let s = b.params[L.bg + a]; for (let c = 0; c < L.C; c++) s += b.params[L.Wg + a * L.C + c] * S.x[c]; return s; });
    const top = z.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, 2).map((x) => x[1]).sort((x, y) => x - y);
    assert.deepEqual([...out.arms].sort((x, y) => x - y), top);
    // the weights are the softmax of the chosen scores, and the gate vector carries exactly them
    const m = Math.max(...out.arms.map((a) => z[a])), e = out.arms.map((a) => Math.exp(z[a] - m)), se = e.reduce((t, v) => t + v, 0);
    out.arms.forEach((a, i) => { assert.ok(Math.abs(out.weights[i] - e[i] / se) < 1e-5); assert.ok(Math.abs(S.g[a] - out.weights[i]) < 1e-6); });
    for (let a = 0; a < cfg.A; a++) if (!out.arms.includes(a)) assert.equal(S.g[a], 0);
  }
});

test('k is clamped to the arms that exist, and ties go to the lower index', () => {
  const b = gated(6), L = B.layout(cfg), S = B.makeScratch(cfg);
  assert.equal(forwardSparse(b, L, text, 10, S, 99).arms.length, cfg.A);
  assert.equal(forwardSparse(b, L, text, 10, S, 0).arms.length, 1);
  const flat = B.createBrain(cfg, 1);
  for (let i = L.Wg; i < L.bg + cfg.A; i++) flat.params[i] = 0; // every gate score equal
  assert.deepEqual(forwardSparse(flat, L, text, 10, S, 2).arms, [0, 1]);
});

test('gradients are exact (finite differences) and unchosen arms get none', () => {
  const b = gated(4);
  const tr = new SparseTrainer(b, { lr: 0, clip: 1e9, k: 2 });
  tr.step(pos.map(() => text), pos);
  const G = Float32Array.from(tr.G), L = B.layout(cfg);
  const loss = () => evaluateSparse(b, text, pos, 2) * 1; // mean nats per character
  const r = B.rng(5);
  let worst = 0, checked = 0;
  for (let k = 0; k < 400; k++) {
    const i = Math.floor(r() * L.size), old = b.params[i];
    // step 1e-2: at 1e-3, float32 rounding in the loss swamps gradients of about 1e-4
    b.params[i] = old + 1e-2; const up = loss();
    b.params[i] = old - 1e-2; const dn = loss();
    b.params[i] = old;
    const num = (up - dn) / 2e-2;
    if (Math.abs(num) + Math.abs(G[i]) < 1e-4) continue;
    checked++;
    worst = Math.max(worst, Math.abs(num - G[i]) / (Math.abs(num) + Math.abs(G[i])));
  }
  assert.ok(checked > 30, `only ${checked} parameters checked`);
  assert.ok(worst < 2e-2, `worst relative gradient error ${worst}`);
  // one character: the arms it does not choose get exactly zero gradient
  const one = new SparseTrainer(b, { lr: 0, clip: 1e9, k: 2 });
  one.step([text], [pos[0]]);
  const chosen = forwardSparse(b, L, text, pos[0], B.makeScratch(cfg), 2).arms;
  for (let a = 0; a < cfg.A; a++) {
    if (chosen.includes(a)) continue;
    const { start, end } = L.arms[a];
    assert.ok(one.G.subarray(start, end).every((v) => v === 0), `arm ${a} was not chosen but got gradient`);
    assert.equal(one.G[L.bg + a], 0, `gate bias of unchosen arm ${a}`);
    assert.ok(one.G.subarray(L.Wg + a * L.C, L.Wg + (a + 1) * L.C).every((v) => v === 0), `gate row of unchosen arm ${a}`);
  }
});

test('a sparse creature learns', () => {
  const big = { ...B.DEFAULT_CFG, A: 6 };
  const b = B.createBrain(big, 1);
  const tr = new SparseTrainer(b, { lr: 3e-3, k: 2 });
  const t = B.encode('the sea is wide and the night is long. '.repeat(30));
  const p = Array.from({ length: 64 }, (_, i) => 16 + i * 9);
  const before = evaluateSparse(b, t, p, 2);
  for (let i = 0; i < 80; i++) tr.step(p.slice(0, 32).map(() => t), p.slice(0, 32));
  assert.ok(evaluateSparse(b, t, p, 2) < before - 0.5);
});

test('lazy Adam leaves unchosen arms exactly unchanged and equals Adam when every arm is chosen', () => {
  const b = gated(8), L = B.layout(cfg);
  const before = Float32Array.from(b.params);
  const lazy = new SparseTrainer(b, { lr: 1e-2, k: 2, lazy: true });
  lazy.step([text], [pos[0]]);
  for (let a = 0; a < cfg.A; a++) {
    const { start, end } = L.arms[a];
    const same = b.params.subarray(start, end).every((x, i) => x === before[start + i]);
    if (!lazy.dirty.includes(a)) assert.ok(same, `unchosen arm ${a} moved`);
    else assert.ok(!same, `chosen arm ${a} did not move`);
  }
  assert.equal(lazy.dirty.length, 2, 'exactly the two chosen arms were updated');
  // with k equal to every arm, lazy Adam is ordinary Adam
  const b1 = gated(9), b2 = gated(9);
  const t1 = new SparseTrainer(b1, { lr: 1e-2, k: cfg.A, lazy: true }), t2 = new SparseTrainer(b2, { lr: 1e-2, k: cfg.A });
  for (let i = 0; i < 5; i++) { t1.step(pos.map(() => text), pos); t2.step(pos.map(() => text), pos); }
  let worst = 0;
  for (let i = 0; i < b1.params.length; i++) worst = Math.max(worst, Math.abs(b1.params[i] - b2.params[i]));
  assert.ok(worst < 1e-6, `lazy and ordinary Adam differ by ${worst}`);
});

test('a lazy step costs about the same with many more arms', () => {
  const t = B.encode('the sea is wide and the night is long. '.repeat(30));
  const p = Array.from({ length: 16 }, (_, i) => 40 + i * 7);
  const time = (A) => {
    const b = B.createBrain({ ...B.DEFAULT_CFG, A, H: 32 }, 1), tr = new SparseTrainer(b, { lr: 1e-3, k: 2, lazy: true });
    tr.step(p.map(() => t), p);
    const t0 = performance.now();
    for (let i = 0; i < 10; i++) tr.step(p.map(() => t), p);
    return performance.now() - t0;
  };
  const small = time(4), big = time(64);
  assert.ok(big < small * 4, `64 arms took ${big.toFixed(0)} ms against ${small.toFixed(0)} ms for 4`);
});
