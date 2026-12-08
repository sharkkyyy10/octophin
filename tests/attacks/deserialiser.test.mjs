// Attacks on the creature file reader. creature.bin travels between CI jobs and to every
// visitor's browser, so a lying header must be refused, never half-loaded.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../../brain/brain.js';

const cfg = { V: 96, n: 16, d: 16, H: 96, A: 3 };
const good = () => ({ meta: { gen: 1 }, hemis: { L: B.createBrain(cfg, 1), R: B.createBrain(cfg, 2) } });

// Rewrite the JSON header of a valid file, keeping the parameter bytes.
function withHeader(edit) {
  const bytes = B.serializeCreature(good());
  const len = new DataView(bytes.buffer).getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len)));
  edit(head);
  const enc = new TextEncoder().encode(JSON.stringify(head));
  const oldStart = Math.ceil((8 + len) / 4) * 4, newStart = Math.ceil((8 + enc.length) / 4) * 4;
  const out = new Uint8Array(newStart + bytes.length - oldStart);
  out.set([79, 67, 84, 79]);
  new DataView(out.buffer).setUint32(4, enc.length, true);
  out.set(enc, 8);
  out.set(bytes.subarray(oldStart), newStart);
  return out;
}

test('a valid creature still round-trips', () => {
  const back = B.deserializeCreature(B.serializeCreature(good()));
  assert.equal(back.hemis.L.cfg.A, 3);
});

test('wrong magic, truncated header and absurd header length are refused', () => {
  const bytes = B.serializeCreature(good());
  const bad = bytes.slice(); bad[0] = 88;
  assert.throws(() => B.deserializeCreature(bad));
  assert.throws(() => B.deserializeCreature(bytes.subarray(0, 6)));
  const huge = bytes.slice(); new DataView(huge.buffer).setUint32(4, 0xffffffff, true);
  assert.throws(() => B.deserializeCreature(huge));
});

test('a hemisphere that points outside the data is refused, not silently truncated', () => {
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[1].offset += 1_000_000; })), /outside|size|length/i);
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].offset = -5; })));
});

test('a config that does not match the parameter count is refused (no giant allocations later)', () => {
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].cfg.A = 1_000_000; })));
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].cfg.H = 95; })));
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].cfg.V = 200; })));
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].cfg = 'x'; })));
});

test('hemisphere names cannot reach object internals', () => {
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].name = '__proto__'; })));
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis[0].name = 'constructor'; })));
  assert.throws(() => B.deserializeCreature(withHeader((h) => { h.hemis = 'L'; })));
});

test('non-finite parameters are refused', () => {
  const c = good();
  c.hemis.L.params[123] = Number.NaN;
  assert.throws(() => B.deserializeCreature(B.serializeCreature(c)), /finite/i);
  c.hemis.L.params[123] = Number.POSITIVE_INFINITY;
  assert.throws(() => B.deserializeCreature(B.serializeCreature(c)), /finite/i);
});

test('misaligned parameter data is refused', () => {
  const bytes = B.serializeCreature(good());
  assert.throws(() => B.deserializeCreature(bytes.subarray(0, bytes.length - 3)));
});
