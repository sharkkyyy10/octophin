// Phase 6: reputation weights, the weighted median, secret re-checks, and attacks on them:
// reputation farming, high-reputation poisoning, and updates that do not reproduce.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';
import { trainArm, updateDistance } from '../brain/feed.js';
import { weight, weightedMedian, pickRechecks, record, ban, capReputation } from '../ci/reputation.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

test('weights: newcomers count a half, nobody counts more than one, banned keys count nothing', () => {
  const rep = {};
  assert.equal(weight(rep, null), 0.5);
  assert.equal(weight(rep, 'k'), 0.5);
  for (let i = 0; i < 10_000; i++) record(rep, 'farmer', true);
  assert.ok(weight(rep, 'farmer') < 1 && weight(rep, 'farmer') > 0.99);
  for (let i = 0; i < 10; i++) record(rep, 'bad', false);
  assert.ok(weight(rep, 'bad') < 0.1);
  ban(rep, 'farmer');
  assert.equal(weight(rep, 'farmer'), 0);
});

test('the weighted median follows weight, ignores zero weights and handles ties', () => {
  assert.equal(weightedMedian([1, 2, 3], [1, 1, 1]), 2);
  assert.equal(weightedMedian([1, 2, 100], [1, 1, 5]), 100);
  assert.equal(weightedMedian([1, 2, 100], [1, 1, 0]), 1.5);
  assert.equal(weightedMedian([5], [0]), 0);
});

test('re-checks are chosen by a secret: fixed for one key, different for another, at least one, capped', () => {
  const a = pickRechecks(200, { key: 'k'.repeat(40), salt: '3:1' });
  assert.deepEqual(a, pickRechecks(200, { key: 'k'.repeat(40), salt: '3:1' }));
  assert.notDeepEqual(a, pickRechecks(200, { key: 'x'.repeat(40), salt: '3:1' }));
  assert.ok(a.length >= 1 && a.length <= 5);
  assert.equal(pickRechecks(1, { key: 'k'.repeat(40), salt: 'z', frac: 0 }).length, 1);
  assert.deepEqual(pickRechecks(0, { key: 'k', salt: 'z' }), []);
});

test('the record stays bounded and keeps banned keys', () => {
  const rep = {};
  for (let i = 0; i < 50; i++) record(rep, `k${i}`, true);
  ban(rep, 'evil');
  const capped = capReputation(rep, 10);
  assert.equal(Object.keys(capped).length, 10);
  assert.ok(capped.evil.banned);
});

test('training is deterministic from the recorded seed and steps (what makes re-checks possible)', () => {
  const c = { meta: {}, hemis: { L: B.createBrain({ V: 96, n: 16, d: 16, H: 96, A: 3 }, 1) } };
  const lesson = 'the sea is wide and the night is long. '.repeat(50);
  const a = trainArm(c, 'L', 1, lesson, { seed: 77, steps: 12 }).update;
  const b = trainArm(c, 'L', 1, lesson, { seed: 77, steps: 12 }).update;
  assert.equal(a.q, b.q);
  assert.equal(updateDistance(a, b), 0);
  assert.ok(updateDistance(a, trainArm(c, 'L', 1, lesson, { seed: 78, steps: 12 }).update) > 0.05);
});

// End to end through ci/merge-updates.mjs on a creature past warm-up.
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-rep-'));
process.env.OCTOPHIN_WORK = work;
process.env.EXAM_SEED = 'reputation-test-key-0123456789abcdef0123';
const C = await import('../ci/common.mjs');

test('updates that do not reproduce get their sender banned and all its updates dropped; honest ones pass', () => {
  const stages = C.loadStages();
  const c = C.newCreature();
  c.meta.stage = 1;
  C.saveCreature(c);
  const lesson = C.lessonText(stages[1], C.SETTINGS.lessonChars, B.rng(c.meta.gen * 13 + c.meta.sleeps * 7 + 3));
  const honest = trainArm(c, 'L', 0, lesson, { seed: 5, steps: 20 }).update;
  const fakeSrc = trainArm(c, 'L', 0, lesson, { seed: 6, steps: 20 }).update;
  // the cheat claims it ran seed 9 for 20 steps, but sends another run's numbers
  const liar = { ...fakeSrc, seed: 9 };
  const mk = (u, who) => ({ key: who, body: JSON.stringify({ ...u, sleeps: 0, who }) });
  const items = [mk(honest, 'a'.repeat(32)), mk(liar, 'b'.repeat(32)), mk(liar, 'b'.repeat(32))];
  // check every update so the test is deterministic
  const f = path.join(work, 'u.json');
  fs.writeFileSync(f, JSON.stringify(items));
  execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', f], {
    env: { ...process.env, CI: '', OCTOPHIN_RECHECK_ALL: '1' }, stdio: 'pipe',
  });
  const rep = JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8'));
  assert.ok(rep.rechecks.some((r) => r.reproduced), JSON.stringify(rep.rechecks));
  assert.ok(rep.rechecks.some((r) => !r.reproduced));
  assert.equal(rep.rejected['recheck-failed'], 2);
  const meta = C.loadCreature().meta;
  assert.equal(meta.reputation['b'.repeat(32)].banned, true);
  assert.ok(!meta.reputation['a'.repeat(32)]?.banned);
  // the banned key is refused outright next time
  fs.writeFileSync(f, JSON.stringify([mk(honest, 'b'.repeat(32))]));
  execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', f], { env: { ...process.env, CI: '' }, stdio: 'pipe' });
  assert.equal(JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8')).rejected.banned, 1);
});

test('reputation farmed with uncheckable updates is worth nothing extra', () => {
  const c = C.loadCreature();
  c.meta.reputation = { ['c'.repeat(32)]: { a: 0, n: 0 } };
  C.saveCreature(c);
  const L = B.layout(c.hemis.L.cfg), len = L.arms[0].end - L.arms[0].start;
  const q = B.bytesToBase64(new Int8Array(len));
  const f = path.join(work, 'u2.json');
  fs.writeFileSync(f, JSON.stringify([{ key: '1', body: JSON.stringify({ gen: 0, hemisphere: 'L', arm: 0, scale: 0.001, q, who: 'c'.repeat(32), sleeps: 0 }) }]));
  execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', f], { env: { ...process.env, CI: '' }, stdio: 'pipe' });
  const rec = C.loadCreature().meta.reputation['c'.repeat(32)];
  assert.deepEqual(rec, { a: 0, n: 0 }, 'an update without seed and steps must not build a track record');
});

test('the live curve counts accepted compute, and "rising" means exam B improves with it', async () => {
  const { liveCurve, rising } = await import('../experiments/phase6.mjs');
  const events = [
    { time: 't0', report: { mean: 3.0 } },
    { time: 't1', browserMerge: { acceptedSteps: 100 }, report: { mean: 2.9 } },
    { time: 't2', browserMerge: { acceptedSteps: 50 }, report: { mean: 2.8 } },
    { time: 't3', browserMerge: { received: 3 }, report: { mean: 2.7 } },
  ];
  const pts = liveCurve(events);
  assert.deepEqual(pts.map((p) => p.compute), [0, 100, 150, 150]);
  assert.equal(rising(pts), true);
  assert.equal(rising(pts.map((p) => ({ ...p, examB: -p.examB }))), false);
  assert.equal(rising(pts.slice(0, 2)), null, 'too few points to say');
});
