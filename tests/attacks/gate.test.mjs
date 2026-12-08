// Gate evasion: coalitions that try to own the coordinate-wise median, poisoned updates
// trained to make the creature worse, maxed-out updates, and wrong-target updates. Each run
// also checks the gate's invariant: anything accepted really gained on A and lost nothing on B.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as B from '../../brain/brain.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-gate-attack-'));
process.env.OCTOPHIN_WORK = work;
process.env.EXAM_SEED = 'gate-attack-key-0123456789abcdef0123456789';
const C = await import('../../ci/common.mjs');
const stages = C.loadStages();
const S = JSON.parse(fs.readFileSync(path.join(ROOT, 'creature.config.json'), 'utf8'));

function run(items) {
  const f = path.join(work, `u-${Math.random().toString(36).slice(2)}.json`);
  fs.writeFileSync(f, JSON.stringify(items));
  execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', f], { env: { ...process.env, CI: '' }, stdio: 'pipe' });
  const rep = JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8'));
  for (const a of Object.values(rep.arms)) {
    if (a.accepted) {
      assert.ok(a.afterA <= a.beforeA - S.mergeMinGain, 'accepted without a gain on A');
      assert.ok(a.afterB <= a.beforeB, 'accepted with a loss on B');
    }
  }
  return rep;
}

const c = C.newCreature();
c.meta.stage = 1;
{
  const t = new B.Trainer(c.hemis.L, { lr: 4e-3 });
  const s = C.makeSampler(stages, 1, 0, B.rng(1));
  for (let i = 0; i < 400; i++) { const [tk, ps] = s(32); t.step(tk, ps); }
}
C.saveCreature(c);
const baseFile = path.join(work, 'base.bin');
fs.copyFileSync(C.CREATURE_FILE, baseFile);
const reset = () => fs.copyFileSync(baseFile, C.CREATURE_FILE);
const unchanged = () => Buffer.compare(fs.readFileSync(C.CREATURE_FILE), fs.readFileSync(baseFile)) === 0;
const st = stages[1];
const trainPos = [];
for (const [s, e] of st.train) for (let p = s + C.N_CTX; p < e; p++) trainPos.push(p);

function trained(arm, lr, steps, seed) {
  const brain = B.cloneBrain(c.hemis.L);
  const before = new Float32Array(B.armSlice(brain, arm));
  const tr = new B.Trainer(brain, { lr: Math.abs(lr), train: { embed: false, gate: false, arms: [arm] } });
  const r = B.rng(seed);
  for (let i = 0; i < steps; i++) {
    const p = Array.from({ length: 32 }, () => trainPos[Math.floor(r() * trainPos.length)]);
    if (lr < 0) {
      // gradient ascent: undo the step twice over, so the arm moves against learning
      const snap = new Float32Array(B.armSlice(brain, arm));
      tr.step(p.map(() => st.tokens), p);
      const now = B.armSlice(brain, arm);
      for (let k = 0; k < now.length; k++) now[k] = snap[k] - (now[k] - snap[k]);
    } else tr.step(p.map(() => st.tokens), p);
  }
  return B.quantizeDelta(B.armSlice(brain, arm), before);
}
const item = (arm, { scale, q }, o = {}, key = 'k') => ({ key, body: JSON.stringify({ gen: c.meta.gen, hemisphere: 'L', arm, scale, q: B.bytesToBase64(q), ...o }) });

test('a poisoned majority cannot own the median: 3 ascent updates outvote 2 honest ones and are rejected', () => {
  reset();
  const honest = [1, 2].map((s) => item(0, trained(0, 2e-3, 200, s)));
  const poison = [3, 4, 5].map((s) => item(0, trained(0, -2e-3, 200, s)));
  const rep = run([...honest, ...poison]);
  assert.equal(rep.arms[0].contributors, 5);
  assert.equal(rep.arms[0].accepted, false, JSON.stringify(rep.arms[0]));
  assert.ok(unchanged());
});

test('a sybil swarm of nine identical poisoned updates is rejected', () => {
  reset();
  const p = trained(2, -3e-3, 200, 7);
  const rep = run(Array.from({ length: 9 }, (_, i) => item(2, p, {}, `s${i}`)));
  assert.equal(rep.arms[2].contributors, 9);
  assert.equal(rep.arms[2].accepted, false);
  assert.ok(unchanged());
});

test('a maxed-out update (every byte at the limit, largest allowed scale) is clipped and rejected', () => {
  reset();
  const L = B.layout(c.hemis.L.cfg), len = L.arms[1].end - L.arms[1].start;
  const q = new Int8Array(len).map((_, i) => (i % 2 ? 127 : -127));
  const rep = run([item(1, { scale: S.mergeMaxScale * 0.999, q })]);
  assert.equal(rep.arms[1].accepted, false);
  assert.ok(unchanged());
});

test('updates aimed at the sleeping hemisphere, an arm it does not have, or a negative zero scale are refused', () => {
  reset();
  const d = trained(0, 2e-3, 20, 9);
  const rep = run([item(0, d, { hemisphere: 'R' }), item(0, d, { arm: 3 }), item(0, d, { arm: 7 }), item(0, d, { scale: -0 })]);
  assert.equal(rep.rejected.stale, 1);
  assert.equal(rep.rejected['bad-arm'], 2);
  assert.equal(rep.rejected['bad-scale'], 1);
  assert.deepEqual(rep.arms, {});
  assert.ok(unchanged());
});

test('a mixed batch: honest arms can win while a poisoned arm in the same batch loses', () => {
  reset();
  const rep = run([...[1, 2, 3].map((s) => item(0, trained(0, 2e-3, 300, s))), item(1, trained(1, -3e-3, 200, 4))]);
  assert.equal(rep.arms[1].accepted, false);
  assert.ok(rep.after.A <= rep.before.A);
});
