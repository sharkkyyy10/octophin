// Phase 5 learners: each infers one task's rule from its own training pairs. They must solve
// what they claim, refuse what they cannot explain, never return the input unchanged as a
// "rule", never mutate their inputs, and stay inside ARC's 30 x 30 limit.
import test from 'node:test';
import assert from 'node:assert/strict';
import { learnLocal, learnCompletion, learnCrop, learnSplit, learnScale } from '../world/arc-learn.js';
import { verify, answer, search, enumerate, score } from '../world/arc.js';

const task = (pairs, tests) => ({ train: pairs.map(([input, output]) => ({ input, output })), test: tests.map(([input, output]) => ({ input, output })) });
const frozen = (g) => JSON.stringify(g);

test('local rules: a colour swap is learned and applied', () => {
  const t = task([[[[1, 2], [2, 1]], [[3, 2], [2, 3]]], [[[1, 1], [0, 2]], [[3, 3], [0, 2]]]], [[[[2, 1], [1, 0]], [[2, 3], [3, 0]]]]);
  const l = learnLocal(t);
  assert.ok(l);
  assert.deepEqual(l.fn(t.test[0].input), t.test[0].output);
});

test('local rules: enclosed background is filled, open background is not', () => {
  const a = [[0, 0, 0, 0, 0], [0, 4, 4, 4, 0], [0, 4, 0, 4, 0], [0, 4, 4, 4, 0], [0, 0, 0, 0, 0]];
  const ao = a.map((r, y) => r.map((v, x) => (y === 2 && x === 2 ? 7 : v)));
  const b = [[4, 4, 4, 0], [4, 0, 4, 0], [4, 4, 4, 0], [0, 0, 0, 0]];
  const bo = b.map((r, y) => r.map((v, x) => (y === 1 && x === 1 ? 7 : v)));
  const t = task([[a, ao], [b, bo]], [[b, bo]]);
  const l = learnLocal(t);
  assert.ok(l, 'no rule found');
  assert.deepEqual(l.fn(b), bo);
});

test('local rules refuse contradictions, the identity, and unseen test situations', () => {
  assert.equal(learnLocal(task([[[[1]], [[2]]], [[[1]], [[3]]]], [[[[1]], [[2]]]])), null);
  assert.equal(learnLocal(task([[[[1, 2]], [[1, 2]]]], [[[[1, 2]], [[1, 2]]]])), null);
  assert.equal(learnLocal(task([[[[1]], [[2]]]], [[[[5]], [[5]]]])), null, 'colour 5 was never seen');
});

test('completion: a masked cell of a mirror-symmetric grid is rebuilt; the box can be returned', () => {
  const full = [[1, 2, 2, 1], [3, 4, 4, 3], [3, 4, 4, 3], [1, 2, 2, 1]];
  const masked = full.map((r, y) => r.map((v, x) => (y === 1 && x === 2 ? 9 : v)));
  const full2 = [[5, 6, 6, 5], [7, 8, 8, 7], [7, 8, 8, 7], [5, 6, 6, 5]];
  const masked2 = full2.map((r, y) => r.map((v, x) => (y === 2 && x === 0 ? 9 : v)));
  const l = learnCompletion(task([[masked, full], [masked2, full2]], [[masked, full]]));
  assert.ok(l);
  assert.deepEqual(l.fn(masked), full);
  const crop = learnCompletion(task([[masked, [[4]]], [masked2, [[7]]]], [[masked, [[4]]]]));
  assert.ok(crop && crop.name.endsWith(':crop'));
});

test('completion: a periodic pattern is repaired from its smallest tile', () => {
  const full = [[1, 2, 1, 2, 1, 2], [3, 4, 3, 4, 3, 4], [1, 2, 1, 2, 1, 2], [3, 4, 3, 4, 3, 4]];
  const m = full.map((r, y) => r.map((v, x) => (y === 2 && x > 2 ? 0 : v)));
  const other = [[5, 6, 5, 6], [6, 5, 6, 5], [5, 6, 5, 6]];
  const mo = other.map((r, y) => r.map((v, x) => (y === 0 && x === 0 ? 0 : v)));
  const l = learnCompletion(task([[m, full], [mo, other]], [[m, full]]));
  assert.ok(l);
  assert.deepEqual(l.fn(m), full);
});

test('crop by rule: the learned rule picks the right object in a new grid', () => {
  const g1 = [[0, 0, 0, 0, 0], [0, 3, 3, 0, 1], [0, 3, 3, 0, 0], [0, 0, 0, 0, 0]];
  const g2 = [[2, 0, 0, 0], [0, 0, 5, 5], [0, 0, 5, 5], [0, 0, 5, 5]];
  const g3 = [[0, 0, 0, 4], [6, 6, 6, 0], [6, 6, 6, 0], [0, 0, 0, 0]];
  const l = learnCrop(task([[g1, [[3, 3], [3, 3]]], [g2, [[5, 5], [5, 5], [5, 5]]]], [[g3, [[6, 6, 6], [6, 6, 6]]]]));
  assert.ok(l);
  assert.deepEqual(l.fn(g3), [[6, 6, 6], [6, 6, 6]]);
});

test('split and combine: halves cut by a line are merged by a learned table', () => {
  const g = (a, b) => [...a.map((r) => [...r]), [5, 5, 5], ...b.map((r) => [...r])];
  const a1 = [[1, 0, 1], [0, 0, 1]], b1 = [[1, 1, 0], [0, 0, 1]];
  const a2 = [[0, 1, 0], [1, 1, 0]], b2 = [[1, 0, 0], [1, 0, 1]];
  const and = (a, b) => a.map((r, y) => r.map((v, x) => (v && b[y][x] ? 8 : 0)));
  const l = learnSplit(task([[g(a1, b1), and(a1, b1)], [g(a2, b2), and(a2, b2)]], [[g(a2, b1), and(a2, b1)]]));
  assert.ok(l);
  assert.deepEqual(l.fn(g(a2, b1)), and(a2, b1));
});

test('scaling: block and tile factors come from the pairs; non-integer factors are refused', () => {
  const t = task([[[[1, 2]], [[1, 1, 2, 2], [1, 1, 2, 2]]], [[[3]], [[3, 3], [3, 3]]]], [[[[4, 5]], [[4, 4, 5, 5], [4, 4, 5, 5]]]]);
  const l = learnScale(t);
  assert.equal(l.name, 'scale:block');
  assert.deepEqual(l.fn([[4, 5]]), t.test[0].output);
  assert.equal(learnScale(task([[[[1, 2]], [[1, 2, 1]]]], [[[[1]], [[1]]]])), null);
});

test('learners never mutate the grids they are given', () => {
  const g = [[0, 1, 0], [1, 9, 1], [0, 1, 0]];
  const before = frozen(g);
  const t = task([[g, [[0, 1, 0], [1, 0, 1], [0, 1, 0]]]], [[g, [[0, 1, 0], [1, 0, 1], [0, 1, 0]]]]);
  for (const l of [learnLocal, learnCompletion, learnCrop, learnSplit, learnScale]) { const r = l(t); if (r) r.fn(g); }
  assert.equal(frozen(g), before);
});

test('learned programs go through the verifier, count as one check, and respect the 30 x 30 limit', () => {
  const t = task([[[[1, 2]], [[2, 1]]], [[[3, 4]], [[4, 3]]]], [[[[5, 6]], [[6, 5]]]]);
  const progs = enumerate(2);
  assert.ok(progs.some((p) => p[0] === '@local'));
  const res = search(t, progs, 3);
  assert.ok(res.checks <= 3);
  const big = Array.from({ length: 16 }, () => Array(16).fill(1));
  const v = verify(['@scale'], task([[[[1]], [[1, 1], [1, 1]]]], [[big, null]]));
  assert.ok(v);
  assert.equal(answer(v, big), null, 'a 32 x 32 answer must be refused');
  assert.equal(score(t, search(t, progs, progs.length).found), 1);
});

test('decision trees: learn a rule that needs two features, copy a mirror partner, and refuse noise', async () => {
  const { learnTree } = await import('../world/arc-learn.js');
  // recolour blue cells (1) to green (3) only on the left half; everything else stays
  const mk = (w) => Array.from({ length: 4 }, (_, y) => Array.from({ length: w }, (_, x) => ((x + y) % 3 === 0 ? 1 : 0)));
  const rule = (g) => g.map((r) => r.map((v, x) => (v === 1 && x < r.length / 2 ? 3 : v)));
  const a = mk(6), b = mk(8), c = mk(10);
  const t = learnTree({ train: [{ input: a, output: rule(a) }, { input: b, output: rule(b) }], test: [{ input: c }] });
  assert.ok(t, 'no tree found');
  // fill the right half with a mirror image of the left half
  const half = [[1, 2, 0, 0], [3, 4, 0, 0]], halfo = [[1, 2, 2, 1], [3, 4, 4, 3]];
  const half2 = [[5, 6, 7, 0, 0, 0]], half2o = [[5, 6, 7, 7, 6, 5]];
  const m = learnTree({ train: [{ input: half, output: halfo }, { input: half2, output: half2o }], test: [{ input: [[8, 9, 0, 0]] }] });
  assert.ok(m, 'no mirror tree found');
  assert.deepEqual(m.fn([[8, 9, 0, 0]]), [[8, 9, 9, 8]]);
  // pure noise cannot be explained with at most 12 leaves
  const r = (await import('../brain/brain.js')).rng(3);
  const noise = () => Array.from({ length: 12 }, () => Array.from({ length: 12 }, () => Math.floor(r() * 10)));
  const n1 = noise(), n2 = noise();
  assert.equal(learnTree({ train: [{ input: n1, output: noise() }, { input: n2, output: noise() }], test: [{ input: n1 }] }), null);
});

test('augmentation voting: agreeing fits answer, a lone fit does not', async () => {
  const { learnVote } = await import('../world/arc-learn.js');
  const t = { train: [{ input: [[1, 2], [2, 1]], output: [[3, 2], [2, 3]] }, { input: [[1, 1], [0, 2]], output: [[3, 3], [0, 2]] }], test: [{ input: [[2, 1], [1, 0]] }] };
  const v = learnVote(t);
  assert.ok(v, 'a colour swap should survive every rotation');
  assert.deepEqual(v.fn([[2, 1], [1, 0]]), [[2, 3], [3, 0]]);
  assert.ok(Number(v.name.split(':')[1]) >= 2);
});

test('learners that combine: crop the largest object, then learn its recolouring', async () => {
  const { learnCompose } = await import('../world/arc-learn.js');
  const g1 = [[0, 0, 0, 0, 0], [0, 3, 3, 0, 1], [0, 3, 3, 0, 0], [0, 0, 0, 0, 0]];
  const g2 = [[2, 0, 0, 0], [0, 0, 3, 3], [0, 0, 3, 3], [0, 0, 3, 3]];
  const g3 = [[0, 0, 0, 4], [3, 3, 3, 0], [3, 3, 3, 0], [0, 0, 0, 0]];
  const recol = (rows, cols) => Array.from({ length: rows }, () => Array(cols).fill(7));
  const l = learnCompose({ train: [{ input: g1, output: recol(2, 2) }, { input: g2, output: recol(3, 2) }], test: [{ input: g3 }] });
  assert.ok(l, 'no composition found');
  assert.match(l.name, /^compose:crop:largest/);
  assert.deepEqual(l.fn(g3), recol(2, 3));
  assert.equal(learnCompose({ train: [{ input: [[1]], output: [[2]] }], test: [{ input: [[1]] }] }), null, 'same-shape tasks are not composed');
});
