// Phase 1 memory: the episodic store's LRU cap, recall, the memory gate, the Fisher estimate
// and the weight-protection penalty (exact gradient, pulls parameters back).
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../brain/brain.js';
import { LessonStore, Hippocampus, contextKey, evaluateWithMemory, fisherDiagonal, ProtectedTrainer, K } from '../brain/hippocampus.js';

const cfg = { V: 96, n: 4, d: 3, H: 5, A: 2 };
const text = B.encode('the sea is wide and the night is long. the sea is deep. '.repeat(20));

test('the store never exceeds its cap and evicts the least recently used context', () => {
  const s = new LessonStore(3);
  s.write(1, 5); s.write(2, 5); s.write(3, 5);
  s.read(1, true); // touch 1: now 2 is the oldest
  s.write(4, 5);
  assert.equal(s.size, 3);
  assert.equal(s.read(2), null, 'least recently used context was not evicted');
  assert.ok(s.read(1) && s.read(3) && s.read(4));
  assert.equal(s.evictions, 1);
  for (let i = 0; i < 10_000; i++) s.write(100 + i, i % 96);
  assert.equal(s.size, 3);
  assert.throws(() => new LessonStore(0));
});

test('a flood of distinct contexts cannot grow memory past 50,000 entries per lesson', () => {
  const h = new Hippocampus();
  const r = B.rng(1);
  const noise = Uint8Array.from({ length: 120_000 }, () => Math.floor(r() * 96));
  for (let p = K; p < noise.length; p++) h.remember('flood', noise, p);
  assert.equal(h.store('flood').size, 50_000);
  assert.ok(h.store('flood').evictions > 60_000);
});

test('invalid next characters are ignored', () => {
  const s = new LessonStore(4);
  s.write(1, 96); s.write(1, -1); s.write(1, 1.5);
  assert.equal(s.size, 0);
});

test('recall pools lessons and gives a proper distribution', () => {
  const h = new Hippocampus();
  for (let p = K; p < text.length; p++) h.remember('a', text, p);
  const r = h.recall(text, 40);
  assert.ok(r && r.n > 0);
  const sum = r.p.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9, `sums to ${sum}`);
  assert.ok(r.p[text[40]] > 0.5, 'a repeated context should predict its next character');
  assert.equal(h.recall(B.encode('zqxjv kwpzz'), 8), null);
  assert.notEqual(contextKey(text, 10), contextKey(text, 11));
});

test('fitting the gate and mixing memory lowers loss on a repetitive text', () => {
  const brain = B.createBrain(cfg, 3);
  const h = new Hippocampus();
  const pos = [];
  for (let p = 8; p < text.length; p++) { h.remember('a', text, p); pos.push(p); }
  const plain = evaluateWithMemory(brain, null, text, pos);
  h.fitGate(brain, pos.map((p) => [text, p]), { steps: 100 });
  const mixed = evaluateWithMemory(brain, h, text, pos);
  assert.ok(mixed < plain * 0.5, `memory should help: ${plain} -> ${mixed}`);
  assert.ok(Math.abs(evaluateWithMemory(brain, null, text, pos) * Math.LN2 - B.evaluate(brain, text, pos)) < 1e-9);
});

test('the Fisher estimate is non-negative, sized like the brain, and larger where gradients are', () => {
  const brain = B.createBrain(cfg, 2);
  const F = fisherDiagonal(brain, [10, 20, 30, 40].map((p) => [text, p]));
  assert.equal(F.length, brain.params.length);
  assert.ok(F.every((v) => v >= 0 && Number.isFinite(v)));
  assert.ok(F.some((v) => v > 0));
  const L = B.layout(cfg);
  // embedding rows of characters that never occur get no gradient
  const unused = B.encode('Q')[0];
  for (let k = 0; k < cfg.d; k++) assert.equal(F[L.E + unused * cfg.d + k], 0);
});

test('the protection penalty has an exact gradient and pulls parameters back to their anchors', () => {
  const brain = B.createBrain(cfg, 5);
  const tr = new ProtectedTrainer(brain, { lr: 0, lambda: 3, clip: 1e9 });
  const F = new Float32Array(brain.params.length).map((_, i) => (i % 7) / 7);
  tr.protect(F);
  const r = B.rng(9);
  for (let i = 0; i < brain.params.length; i++) brain.params[i] += (r() - 0.5) * 0.1;
  // gradient check of the penalty alone: G after applyAdam's addition equals lambda*F*(P-theta)
  tr.G.fill(0);
  tr.applyAdam();
  for (const i of [3, 50, 200, 400]) {
    const old = brain.params[i];
    brain.params[i] = old + 1e-3; const up = tr.penalty();
    brain.params[i] = old - 1e-3; const dn = tr.penalty();
    brain.params[i] = old;
    const num = (up - dn) / 2e-3;
    assert.ok(Math.abs(num - tr.G[i]) < 1e-3 * Math.max(1, Math.abs(num)), `param ${i}: ${num} vs ${tr.G[i]}`);
  }
  const strong = new ProtectedTrainer(brain, { lr: 1e-2, lambda: 50, clip: 1e9 });
  strong.protect(new Float32Array(brain.params.length).fill(1), tr.anchors[0].theta);
  const before = strong.penalty();
  for (let s = 0; s < 50; s++) { strong.G.fill(0); strong.applyAdam(); }
  assert.ok(strong.penalty() < before * 0.5, `penalty ${before} -> ${strong.penalty()}`);
  assert.throws(() => strong.protect(new Float32Array(3)));
});
