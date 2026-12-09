// Capacity: widening every arm keeps predictions unchanged, leaves room to learn, and the widest
// arm's update still fits the relay's limits.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SETTINGS = JSON.parse(fs.readFileSync(path.join(ROOT, 'creature.config.json'), 'utf8'));
const text = B.encode('Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do.');
const pos = [20, 30, 40, 50, 60, 70, 80];

function gated(seed) {
  const cfg = { ...B.DEFAULT_CFG, A: 3 };
  const b = B.createBrain(cfg, seed);
  const L = B.layout(cfg), r = B.rng(seed + 1);
  for (let i = L.Wg; i < L.bg + cfg.A; i++) b.params[i] = r() - 0.5;
  return b;
}

test('widening every arm preserves predictions exactly, and keeps growth (addArm) working', () => {
  const b = gated(3);
  const w = B.widenArms(b, SETTINGS.hiddenSize, B.rng(4));
  assert.equal(w.cfg.H, SETTINGS.hiddenSize);
  assert.equal(B.evaluate(w, text, pos), B.evaluate(b, text, pos));
  const g = B.addArm(w, 1, B.rng(5), 0);
  assert.ok(Math.abs(B.evaluate(g, text, pos) - B.evaluate(b, text, pos)) < 1e-6);
  assert.throws(() => B.widenArms(b, b.cfg.H));
});

test('the new units learn: their output weights move after training', () => {
  const w = B.widenArms(gated(6), SETTINGS.hiddenSize, B.rng(7));
  const tr = new B.Trainer(w, { lr: 3e-3 });
  const before = B.evaluate(w, text, pos);
  for (let i = 0; i < 60; i++) tr.step(pos.map(() => text), pos);
  const arm = B.layout(w.cfg).arms[0];
  let moved = 0;
  for (let v = 0; v < w.cfg.V; v++) for (let j = 96; j < w.cfg.H; j++) if (w.params[arm.W2 + v * w.cfg.H + j] !== 0) moved++;
  assert.ok(moved > 0, 'new units never learned');
  assert.ok(B.evaluate(w, text, pos) < before);
});

test('the widest arm update fits the relay: payload and body limits', () => {
  const src = fs.readFileSync(path.join(ROOT, 'worker/index.js'), 'utf8');
  const maxQ = Number(src.match(/MAX_Q_CHARS = ([\d_]+)/)[1].replace(/_/g, ''));
  const maxBody = Number(src.match(/MAX_BODY = ([\d_]+)/)[1].replace(/_/g, ''));
  const w = B.widenArms(gated(8), SETTINGS.hiddenSize, B.rng(9));
  const q = new Int8Array(B.armSlice(w, 0).length).fill(-127);
  const b64 = B.bytesToBase64(q);
  assert.ok(b64.length <= maxQ, `arm payload ${b64.length} > ${maxQ}`);
  const body = JSON.stringify({ gen: 99999, hemisphere: 'L', arm: 23, scale: 0.012345678, q: b64, who: 'a'.repeat(32), seed: 4294967295, steps: 1000000, sleeps: 99999, text: 'x'.repeat(20000), teacher: 'a'.repeat(48) });
  assert.ok(body.length <= maxBody, `largest body ${body.length} > ${maxBody}`);
  assert.ok(SETTINGS.maxArms <= 64, 'the relay accepts arm indices below 64');
});

test('a widened creature still round-trips through the file format and the reader limits', () => {
  const w = B.widenArms(gated(10), SETTINGS.hiddenSize, B.rng(11));
  const back = B.deserializeCreature(B.serializeCreature({ meta: { gen: 1 }, hemis: { L: w, R: gated(12) } }));
  assert.equal(back.hemis.L.cfg.H, SETTINGS.hiddenSize);
  assert.equal(back.hemis.R.cfg.H, 96, 'hemispheres may differ in width');
});
