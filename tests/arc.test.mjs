// Phase 5: DSL primitives, the verifier, two-attempt scoring, search budgets, and the rule that
// no training code path can reach the public evaluation set.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PRIMS, NAMES, apply, verify, answer, search, score, same, enumerate, uniformOrder, ProposalPrior, fitColours } from '../world/arc.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const g = [[1, 2, 0], [3, 4, 0]];

test('primitives do what their names say', () => {
  assert.deepEqual(PRIMS.rot90(g), [[3, 1], [4, 2], [0, 0]]);
  assert.ok(same(PRIMS.rot90(PRIMS.rot270(g)), g));
  assert.ok(same(PRIMS.rot180(PRIMS.rot180(g)), g));
  assert.deepEqual(PRIMS.flipH(g), [[0, 2, 1], [0, 4, 3]]);
  assert.deepEqual(PRIMS.crop([[0, 0, 0], [0, 5, 0], [0, 0, 0]]), [[5]]);
  assert.deepEqual(PRIMS.tile2([[7]]), [[7, 7], [7, 7]]);
  assert.deepEqual(PRIMS.fallDown([[1, 0], [0, 0], [0, 2]]), [[0, 0], [0, 0], [1, 2]]);
  assert.equal(PRIMS.crop([[0, 0], [0, 0]]), null, 'an empty crop is no answer');
  for (const n of NAMES) assert.equal(typeof PRIMS[n], 'function');
});

test('programs that would exceed 30x30 are refused', () => {
  const big = Array.from({ length: 12 }, () => Array(12).fill(1));
  assert.equal(apply(['tile3'], big), null);
});

test('the verifier checks every training pair and can fit one consistent colour map', () => {
  const task = { train: [{ input: [[1, 2]], output: [[2, 1]] }, { input: [[3, 4]], output: [[4, 3]] }], test: [{ input: [[5, 6]], output: [[6, 5]] }] };
  assert.ok(verify(['flipH'], task));
  assert.equal(verify(['rot180', 'transpose'], task), null);
  const recol = { train: [{ input: [[1, 2]], output: [[2, 8]] }], test: [{ input: [[2, 1]], output: [[8, 2]] }] };
  const v = verify(['flipH'], recol);
  assert.ok(v && v.map);
  assert.deepEqual(answer(v, recol.test[0].input), [[8, 2]]);
  assert.equal(fitColours([[[1, 1]]], [[[2, 3]]]), null, 'one colour cannot map to two');
});

test('two attempts per test, distinct answers only, and the budget is a hard limit', () => {
  const task = { train: [{ input: [[1, 2], [3, 4]], output: [[4, 3], [2, 1]] }], test: [{ input: [[5, 6], [7, 8]], output: [[8, 7], [6, 5]] }] };
  const res = search(task, enumerate(2), 10_000);
  assert.ok(res.found.length <= 2);
  assert.equal(score(task, res.found), 1);
  assert.ok(search(task, enumerate(2), 3).checks <= 3);
  const hopeless = { train: [{ input: [[1]], output: [[1, 2, 3, 4, 5, 6, 7]] }], test: task.test };
  const spent = search(hopeless, enumerate(2), 37);
  assert.equal(spent.checks, 37);
  assert.equal(spent.found.length, 0);
  const wrong = { ...task, test: [{ input: task.test[0].input, output: [[0]] }] };
  assert.equal(score(wrong, res.found), 0);
});

test('the uniform order is a permutation and the prior ranks learned primitives first', () => {
  const u = uniformOrder(3);
  assert.equal(u.length, enumerate(2).length);
  assert.equal(new Set(u.map((p) => p.join('+'))).size, u.length);
  const prior = new ProposalPrior();
  const t = { train: [{ input: [[1, 2]], output: [[2, 1]] }], test: [] };
  for (let i = 0; i < 5; i++) prior.learn(t, ['flipH']);
  assert.deepEqual(prior.order(t)[0], ['flipH']);
});

test('no training code path can reach the public evaluation set', () => {
  // Static: only the evaluation step of the Phase 5 experiment calls loadEvaluation, and only
  // after its training loop; no other source file mentions the evaluation data.
  const files = [];
  const walk = (d) => { for (const f of fs.readdirSync(d)) { const p = path.join(d, f); if (fs.statSync(p).isDirectory()) { if (!['node_modules', 'data', '.git', 'dist', 'tests'].includes(f)) walk(p); } else if (/\.(m?js|ts)$/.test(f)) files.push(p); } };
  walk(ROOT);
  const users = files.filter((f) => /loadEvaluation|evaluation\.json/.test(fs.readFileSync(f, 'utf8'))).map((f) => path.relative(ROOT, f)).sort();
  assert.deepEqual(users, ['experiments/phase5.mjs', 'world/arc-data.js']);
  const src = fs.readFileSync(path.join(ROOT, 'experiments/phase5.mjs'), 'utf8');
  assert.ok(src.indexOf('loadEvaluation') > src.indexOf('--- training'), 'the evaluation set is loaded before training ends');
  assert.ok(!/import\s*\{[^}]*loadEvaluation[^}]*\}\s*from/.test(src), 'evaluation must not be a static import');
  // Data: no evaluation task is also a training task.
  const tr = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/arc/training.json'), 'utf8'));
  const ev = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/arc/evaluation.json'), 'utf8'));
  assert.equal(Object.keys(tr).length, 1000);
  assert.equal(Object.keys(ev).length, 120);
  assert.ok(Object.keys(ev).every((id) => !(id in tr)));
});
