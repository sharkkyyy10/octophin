// Attacks on the browser-update gate. The v0 gate accepted an update trained on its public
// exam (5.25 -> 2.71 bpc of pure memorisation). With secret held-out blocks and two exams:
//   * an update trained on the public "last 10%" (where v0's exam was) gains nothing special,
//   * even an insider who knew exam A is caught: the gain shows on A but not on B,
//   * honest updates trained on the lesson are accepted,
//   * noise, stale, oversized and malformed updates are rejected,
//   * nothing merges during the warm-up lesson.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-gate-'));
process.env.OCTOPHIN_WORK = work;
process.env.EXAM_SEED = 'gate-test-key-0123456789abcdef0123456789';
const C = await import('../ci/common.mjs');
const stages = C.loadStages();

function run(file) {
  execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', file], { env: { ...process.env, CI: '' }, stdio: 'pipe' });
  return JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8'));
}

function creatureAt(stage) {
  const c = C.newCreature();
  c.meta.stage = stage;
  const t = new B.Trainer(c.hemis.L, { lr: 4e-3 });
  const s = C.makeSampler(stages, stage, 0, B.rng(1));
  for (let i = 0; i < 400; i++) { const [tk, ps] = s(32); t.step(tk, ps); }
  C.saveCreature(c);
  return c;
}

function updateFrom(c, arm, positions, steps, seed) {
  const brain = B.cloneBrain(c.hemis[c.meta.awake]);
  const before = new Float32Array(B.armSlice(brain, arm));
  const tr = new B.Trainer(brain, { lr: 2e-3, train: { embed: false, gate: false, arms: [arm] } });
  const r = B.rng(seed), st = stages[c.meta.stage];
  for (let i = 0; i < steps; i++) { const p = Array.from({ length: 32 }, () => positions[Math.floor(r() * positions.length)]); tr.step(p.map(() => st.tokens), p); }
  const { scale, q } = B.quantizeDelta(B.armSlice(brain, arm), before);
  return { key: `k${seed}`, body: JSON.stringify({ gen: c.meta.gen, hemisphere: c.meta.awake, arm, scale, q: B.bytesToBase64(q) }) };
}

function write(items) { const f = path.join(work, `u-${Math.random().toString(36).slice(2)}.json`); fs.writeFileSync(f, JSON.stringify(items)); return f; }

const base = creatureAt(1);
const st = stages[1];
const baseFile = path.join(work, 'base.bin');
fs.copyFileSync(C.CREATURE_FILE, baseFile);
const reset = () => fs.copyFileSync(baseFile, C.CREATURE_FILE);

test('insider attack: training on exam A positions is caught by exam B', () => {
  reset();
  const rep = run(write([updateFrom(base, 1, st.examA, 300, 9)]));
  const arm = rep.arms[1];
  assert.ok(arm.afterA < arm.beforeA - 0.05, `the attack should look great on exam A (${arm.beforeA} -> ${arm.afterA})`);
  assert.equal(arm.accepted, false, `memorising exam A must be rejected (B ${arm.beforeB} -> ${arm.afterB})`);
  assert.equal(arm.reason, 'inconsistent');
});

test('honest updates trained on the lesson are accepted', () => {
  reset();
  const trainPos = [];
  for (const [s, e] of st.train) for (let p = s + C.N_CTX; p < e; p++) trainPos.push(p);
  const rep = run(write([1, 2, 3].map((seed) => updateFrom(base, 0, trainPos, 300, seed))));
  assert.equal(rep.arms[0].contributors, 3);
  assert.equal(rep.arms[0].accepted, true, JSON.stringify(rep.arms[0]));
  assert.ok(rep.after.A < rep.before.A && rep.after.B < rep.before.B);
});

test('the v0 exploit (training on the public tail where the old exam was) gains nothing special', () => {
  reset();
  const tail = [];
  for (let p = Math.floor(st.tokens.length * 0.9) + C.N_CTX; p < st.tokens.length; p++) tail.push(p);
  const rep = run(write([updateFrom(base, 1, tail, 300, 11)]));
  const arm = rep.arms[1];
  const fakeJump = arm.beforeA - arm.afterA;
  assert.ok(fakeJump < 0.5, `exam A must not show a large fake jump (got ${fakeJump.toFixed(3)} bits/char)`);
});

test('random noise, stale generation, wrong size and bad scale are rejected', () => {
  reset();
  const L = B.layout(base.hemis.L.cfg), len = L.arms[0].end - L.arms[0].start, r = B.rng(5);
  const q = new Int8Array(len).map(() => Math.round((r() * 2 - 1) * 127));
  const mk = (o) => ({ key: 'x', body: JSON.stringify({ gen: base.meta.gen, hemisphere: base.meta.awake, arm: 0, scale: 0.05, q: B.bytesToBase64(q), ...o }) });
  const rep = run(write([mk({}), mk({}), mk({}), mk({ gen: 99 }), mk({ q: B.bytesToBase64(new Int8Array(10)) }), mk({ scale: 5 }), { key: 'y', body: '{not json' }]));
  assert.equal(rep.arms[0].accepted, false);
  assert.equal(rep.rejected.stale, 1);
  assert.equal(rep.rejected['bad-size'], 1);
  assert.equal(rep.rejected['bad-scale'], 1);
  assert.equal(rep.rejected['bad-json'], 1);
  assert.equal(rep.after.A, rep.before.A);
});

test('nothing merges during the warm-up lesson', () => {
  const c = creatureAt(0);
  const rep = run(write([updateFrom(c, 0, stages[0].examA, 50, 3)]));
  assert.equal(rep.rejected['warm-up'], 1);
  assert.deepEqual(rep.arms, {});
  reset();
});
