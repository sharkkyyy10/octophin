// The ruler's protection: sealed Exam C is disjoint from training and from exams A and B, leaves
// A and B exactly as they were, is read by no decision code, and gate noise is keyed and bounded.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
process.env.EXAM_SEED = 'examc-test-key-0123456789abcdef0123456789';
const { splitStage, gateNoise, BLOCK } = await import('../ci/common.mjs');

const r = B.rng(42);
const words = ['sea', 'arm', 'night', 'wave', 'light', 'stone', 'dream', 'tide', 'salt', 'moon'];
const tokens = B.encode(Array.from({ length: 30000 }, () => words[Math.floor(r() * words.length)]).join(' '));
const KEY = 'k'.repeat(40);
const inside = (p, ranges) => ranges.some(([s, e]) => p >= s && p < e);

test('exam C is disjoint from training and from exams A and B', () => {
  const s = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500, sealed: 0.05 });
  assert.ok(s.heldC.length >= 1);
  for (const p of s.examC) {
    assert.ok(inside(p, s.heldC), 'exam C position outside its blocks');
    assert.ok(!inside(p, s.train), 'exam C position in training');
    assert.ok(!inside(p, s.heldA) && !inside(p, s.heldB), 'exam C overlaps A or B');
    assert.equal(Math.floor((p - 16) / BLOCK), Math.floor(p / BLOCK), 'context crosses into another block');
  }
});

test('sealing exam C leaves exams A and B exactly as they were', () => {
  const sealed = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500, sealed: 0.05 });
  const open = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500, sealed: 0 });
  assert.deepEqual(sealed.examA, open.examA);
  assert.deepEqual(sealed.examB, open.examB);
  assert.deepEqual(sealed.heldA, open.heldA);
  assert.equal(open.heldC.length, 0);
  const trainChars = (x) => x.train.reduce((t, [a, b]) => t + b - a, 0);
  assert.equal(trainChars(open) - trainChars(sealed), sealed.heldC.reduce((t, [a, b]) => t + b - a, 0));
});

test('no decision code reads exam C: only the audit, the split and the leak check may', () => {
  const files = [];
  const walk = (d) => { for (const f of fs.readdirSync(d)) { const p = path.join(d, f); if (fs.statSync(p).isDirectory()) { if (!['node_modules', 'data', '.git', 'dist', 'tests', 'results'].includes(f)) walk(p); } else if (/\.(m?js|ts)$/.test(f)) files.push(p); } };
  walk(ROOT);
  const readers = files.filter((f) => /\b(examC|heldC)\b/.test(fs.readFileSync(f, 'utf8'))).map((f) => path.relative(ROOT, f)).sort();
  assert.deepEqual(readers, ['ci/common.mjs', 'experiments/audit-examc.mjs']);
});

test('gate noise is keyed, deterministic, centred and small', () => {
  assert.equal(gateNoise('select:5:2', 0.005), gateNoise('select:5:2', 0.005));
  assert.notEqual(gateNoise('select:5:2', 0.005), gateNoise('select:5:3', 0.005));
  assert.equal(gateNoise('x', 0), 0);
  const xs = Array.from({ length: 4000 }, (_, i) => gateNoise(`s:${i}`, 0.005));
  const mean = xs.reduce((t, x) => t + x, 0) / xs.length;
  const meanAbs = xs.reduce((t, x) => t + Math.abs(x), 0) / xs.length;
  assert.ok(Math.abs(mean) < 0.0005, `mean ${mean}`);
  assert.ok(Math.abs(meanAbs - 0.005) < 0.0007, `mean absolute ${meanAbs} should be near the scale`);
  assert.ok(xs.every(Number.isFinite));
});
