// Phase 4 plasticity: rule bounds, update clipping, gradient-free behaviour and task maths.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../brain/brain.js';
import { clampRule, mutateRule, hebbianStep, markovTask, stepsToLearn, RULE_BOUNDS, MAX_UPDATE_NORM, NEUTRAL_RULE } from '../brain/plastic.js';

const cfg = { V: 96, n: 4, d: 8, H: 32, A: 2 };

test('rules are clamped to their bounds and junk becomes zero', () => {
  const r = clampRule({ eta: 9, A: -99, B: 0.5, C: Number.NaN, D: 'x' });
  assert.deepEqual(r, { eta: RULE_BOUNDS.eta[1], A: RULE_BOUNDS.A[0], B: 0.5, C: 0, D: 0 });
  const rand = B.rng(1);
  let m = { ...NEUTRAL_RULE };
  for (let i = 0; i < 2000; i++) {
    m = mutateRule(m, rand, 5);
    for (const [k, [lo, hi]] of Object.entries(RULE_BOUNDS)) assert.ok(m[k] >= lo && m[k] <= hi, `${k}=${m[k]}`);
  }
});

test('the neutral rule changes nothing; the most extreme rule moves weights by at most the clip', () => {
  const text = B.encode('abcabcabd'.repeat(50));
  const pos = Array.from({ length: 16 }, (_, i) => 10 + i * 5);
  const b = B.createBrain(cfg, 2);
  const before = new Float32Array(b.params);
  hebbianStep(b, [NEUTRAL_RULE, NEUTRAL_RULE], pos.map(() => text), pos);
  assert.deepEqual(b.params, before);
  const wild = { eta: RULE_BOUNDS.eta[1], A: 2, B: 1, C: 1, D: 0.1 };
  for (let s = 0; s < 200; s++) hebbianStep(b, [wild, wild], pos.map(() => text), pos);
  assert.ok(b.params.every(Number.isFinite), 'weights went non-finite');
  const L = B.layout(cfg);
  let d2 = 0;
  const w0 = L.arms[0].W2;
  // one more step moves one arm by at most MAX_UPDATE_NORM
  const snap = new Float32Array(b.params);
  hebbianStep(b, [wild, NEUTRAL_RULE], pos.map(() => text), pos);
  for (let i = w0; i < L.arms[0].b2; i++) d2 += (b.params[i] - snap[i]) ** 2;
  assert.ok(Math.sqrt(d2) <= MAX_UPDATE_NORM + 1e-5);
  for (let i = L.arms[1].start; i < L.arms[1].end; i++) assert.equal(b.params[i], snap[i], 'an arm with a neutral rule moved');
});

test('the pure Hebbian term is gradient-free: it moves W2 along pre x post without backprop', () => {
  const text = B.encode('xyxyxyxyxyxy'.repeat(10));
  const b = B.createBrain(cfg, 3);
  const L = B.layout(cfg), S = B.makeScratch(cfg);
  const pos = [20];
  B.forwardInto(b, L, text, 20, S);
  const y = text[20], p = new Float32Array(S.p), h = new Float32Array(S.h);
  const snap = new Float32Array(b.params);
  hebbianStep(b, [{ eta: 0.1, A: 1, B: 0, C: 0, D: 0 }, NEUTRAL_RULE], [text], pos);
  for (const [v, j] of [[y, 0], [y, 5], [3, 7]]) {
    const i = L.arms[0].W2 + v * cfg.H + j;
    const expect = 0.1 * h[j] * ((v === y ? 1 : 0) - p[v]);
    assert.ok(Math.abs((b.params[i] - snap[i]) - expect) < 1e-6);
  }
});

test('synthetic languages are deterministic with a sensible entropy rate', () => {
  const a = markovTask(5), b = markovTask(5), c = markovTask(6);
  assert.equal(a.text, b.text);
  assert.notEqual(a.text, c.text);
  assert.ok(a.entropy > 0.2 && a.entropy < Math.log2(8));
  assert.equal(new Set(a.text).size <= 8, true);
});

test('a helpful rule learns a language in fewer steps than backprop alone', () => {
  const t = markovTask(2);
  const plain = stepsToLearn(null, t, { maxSteps: 1500 });
  const hebb = stepsToLearn([{ eta: 0.05, A: 1, B: 0, C: 0, D: 0 }, { eta: 0.05, A: 1, B: 0, C: 0, D: 0 }], t, { maxSteps: 1500 });
  assert.ok(hebb < plain, `${hebb} vs ${plain}`);
});
