// The brain's maths: exact gradients (finite differences), frozen parts stay frozen,
// growth preserves behaviour, the file format round-trips, update deltas quantise safely.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../brain/brain.js';

const cfg = { V: 96, n: 4, d: 3, H: 5, A: 3 };
const text = B.encode('hello world, the octopus dreams of dolphins.');
const pos = [6, 10, 20, 30];

function lossOf(b, teacher, alpha) {
  const L = B.layout(b.cfg), S = B.makeScratch(b.cfg);
  let l = 0;
  for (const p of pos) {
    const pr = B.forwardInto(b, L, text, p, S), y = text[p];
    if (!teacher) l += -Math.log(pr[y]);
    else {
      const q = B.forwardInto(teacher, B.layout(teacher.cfg), text, p, B.makeScratch(teacher.cfg));
      for (let v = 0; v < b.cfg.V; v++) { const t = (1 - alpha) * q[v] + (v === y ? alpha : 0); if (t > 0) l += -t * Math.log(pr[v]); }
    }
  }
  return l / pos.length;
}

function randomGate(b, seed) {
  const L = B.layout(b.cfg), r = B.rng(seed);
  for (let i = L.Wg; i < L.bg + b.cfg.A; i++) b.params[i] = r() - 0.5;
}

for (const [label, train, teacherOn] of [['all parameters', {}, false], ['one arm only', { embed: false, gate: false, arms: [1] }, false], ['distillation', {}, true]]) {
  test(`gradients are exact: ${label}`, () => {
    const b = B.createBrain(cfg, 3);
    randomGate(b, 9);
    const teacher = teacherOn ? B.createBrain(cfg, 77) : null;
    const tr = new B.Trainer(b, { train, clip: 1e9 });
    tr.lr = 0;
    tr.step(pos.map(() => text), pos, teacherOn ? { teacher, alpha: 0.4 } : {});
    const G = tr.G, L = B.layout(cfg), r2 = B.rng(5);
    let maxRel = 0, checked = 0, leaks = 0;
    for (let k = 0; k < 300; k++) {
      const i = Math.floor(r2() * L.size), old = b.params[i];
      const inRange = tr.ranges.some(([s, e]) => i >= s && i < e);
      b.params[i] = old + 1e-2; const lp = lossOf(b, teacher, 0.4);
      b.params[i] = old - 1e-2; const lm = lossOf(b, teacher, 0.4);
      b.params[i] = old;
      const num = (lp - lm) / 2e-2;
      if (!inRange) { if (G[i] !== 0) leaks++; continue; }
      const rel = Math.abs(num) + Math.abs(G[i]) < 2e-3 ? 0 : Math.abs(num - G[i]) / (Math.abs(num) + Math.abs(G[i]));
      maxRel = Math.max(maxRel, rel);
      checked++;
    }
    assert.ok(checked > 50, `checked ${checked}`);
    assert.ok(maxRel < 1e-2, `max relative gradient error ${maxRel}`);
    assert.equal(leaks, 0, 'frozen parameters received gradient');
  });
}

test('growth without noise preserves predictions (to float rounding); with evolution noise, nearly', () => {
  const b = B.createBrain(cfg, 4);
  randomGate(b, 1);
  const exact = B.addArm(b, 1, Math.random, 0);
  assert.equal(exact.cfg.A, 4);
  assert.ok(Math.abs(lossOf(exact) - lossOf(b)) < 1e-6);
  const noisy = B.addArm(b, 1, B.rng(3), 1e-3);
  assert.ok(Math.abs(lossOf(noisy) - lossOf(b)) < 1e-3);
});

test('creature file round-trips bit for bit', () => {
  const b = B.createBrain(cfg, 4), g = B.addArm(b, 1, Math.random, 0);
  const back = B.deserializeCreature(B.serializeCreature({ meta: { gen: 3, name: 'x' }, hemis: { L: b, R: g } }));
  assert.equal(back.meta.gen, 3);
  assert.equal(back.hemis.R.cfg.A, 4);
  assert.ok(back.hemis.L.params.every((v, i) => v === b.params[i]));
  assert.ok(back.hemis.R.params.every((v, i) => v === g.params[i]));
});

test('arm deltas survive int8 quantisation and base64 transport', () => {
  const g = B.createBrain(cfg, 4);
  const before = B.armSlice(g, 0), after = before.map((v, i) => v + 0.01 * Math.sin(i));
  const { scale, q } = B.quantizeDelta(after, before);
  const bytes = B.base64ToBytes(B.bytesToBase64(q));
  const dq = B.dequantize(new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length), scale);
  for (let i = 0; i < dq.length; i++) assert.ok(Math.abs(dq[i] - 0.01 * Math.sin(i)) <= scale / 2 + 1e-7);
});
