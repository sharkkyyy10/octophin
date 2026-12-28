// Neurogenesis: growing during training keeps predictions (with no noise), splits the arm the gate
// relies on most, carries every Adam moment to its place in the new layout, and the grown creature
// keeps learning.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../brain/brain.js';
import { growBusiestArm } from '../brain/grow.js';

const cfg = { ...B.DEFAULT_CFG, n: 8, d: 4, H: 12, A: 3 };
const text = B.encode('the quick brown fox jumps over the lazy dog. '.repeat(6));
const pos = Array.from({ length: 40 }, (_, i) => 10 + i * 5);

function trained() {
  const b = B.createBrain(cfg, 7), tr = new B.Trainer(b, { lr: 5e-3 });
  for (let i = 0; i < 30; i++) tr.step(pos.map(() => text), pos);
  return { b, tr };
}

test('growth keeps predictions, splits the busiest arm and carries the optimiser state', () => {
  const { b, tr } = trained();
  const usage = B.armUsage(b, text, pos), busiest = usage.indexOf(Math.max(...usage));
  const g = growBusiestArm(b, tr, text, pos, B.rng(1), 0);
  assert.equal(g.split, busiest);
  assert.equal(g.brain.cfg.A, 4);
  assert.ok(Math.abs(B.evaluate(g.brain, text, pos) - B.evaluate(b, text, pos)) < 1e-4);
  assert.equal(g.trainer.t, tr.t);
  assert.equal(g.trainer.lr, tr.lr);
  const Lo = B.layout(b.cfg), Ln = B.layout(g.brain.cfg), C = Lo.C, A = 3;
  for (const key of ['m', 'v']) {
    const o = tr[key], n = g.trainer[key];
    for (let i = 0; i < b.cfg.V * b.cfg.d; i++) assert.equal(n[Ln.E + i], o[Lo.E + i]);
    for (let a = 0; a < A; a++) {
      for (let i = 0; i < C; i++) assert.equal(n[Ln.Wg + a * C + i], o[Lo.Wg + a * C + i]);
      assert.equal(n[Ln.bg + a], o[Lo.bg + a]);
      const so = Lo.arms[a], sn = Ln.arms[a];
      for (let i = 0; i < so.end - so.start; i++) assert.equal(n[sn.start + i], o[so.start + i]);
    }
    for (let i = 0; i < C; i++) assert.equal(n[Ln.Wg + A * C + i], o[Lo.Wg + busiest * C + i]);
    assert.equal(n[Ln.bg + A], o[Lo.bg + busiest]);
    const sk = Lo.arms[busiest], sn = Ln.arms[A];
    for (let i = 0; i < sk.end - sk.start; i++) assert.equal(n[sn.start + i], o[sk.start + i]);
    assert.ok(o.some((x) => x !== 0), `${key} is not all zero, so the check means something`);
  }
});

test('the grown creature keeps learning', () => {
  const { b, tr } = trained();
  const g = growBusiestArm(b, tr, text, pos, B.rng(2));
  const before = B.evaluate(g.brain, text, pos);
  for (let i = 0; i < 40; i++) g.trainer.step(pos.map(() => text), pos);
  assert.ok(B.evaluate(g.brain, text, pos) < before);
});
