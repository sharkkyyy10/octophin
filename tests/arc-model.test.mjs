// Phase 5 research direction 2: the network trained on one task's own pairs at solve time.
import test from 'node:test';
import assert from 'node:assert/strict';
import { learnModel } from '../world/arc-model.js';

const lcg = (s) => { let a = s; return () => { a = (a * 1103515245 + 12345) % 2147483648; return a / 2147483648; }; };
const swap = (g) => g.map((r) => r.map((v) => (v === 1 ? 2 : v === 2 ? 1 : v)));
const grid = (s, n, colours) => { const r = lcg(s); return Array.from({ length: n }, () => Array.from({ length: n }, () => colours[Math.floor(r() * colours.length)])); };
const grow = (g) => g.map((r, y) => r.map((v, x) => (v !== 0 ? v : [[-1, 0], [1, 0], [0, -1], [0, 1]].map(([a, b]) => (g[y + a] || [])[x + b]).find((c) => c > 0) || 0)));
const dots = (s, colours) => { const g = Array.from({ length: 8 }, () => Array(8).fill(0)); const r = lcg(s); for (let i = 0; i < 3; i++) g[1 + Math.floor(r() * 6)][1 + Math.floor(r() * 6)] = colours[Math.floor(r() * colours.length)]; return g; };

test('learns a colour-specific rule and answers a new grid', () => {
  const train = [1, 2, 3].map((s) => { const g = grid(s, 6, [0, 0, 1, 2]); return { input: g, output: swap(g) }; });
  const g = grid(4, 6, [0, 0, 1, 2]);
  const m = learnModel({ train, test: [{ input: g }] });
  assert.ok(m);
  assert.deepEqual(m.fn(g), swap(g));
});

test('learns a colour-agnostic rule that carries over to unseen colours', () => {
  // training dots use colours 1-4, the test grid only 5-9: no colour of it was ever seen
  const train = [11, 12, 13, 14].map((s) => ({ input: dots(s, [1, 2, 3, 4]), output: grow(dots(s, [1, 2, 3, 4])) }));
  const g = dots(77, [5, 6, 7, 8, 9]);
  const m = learnModel({ train, test: [{ input: g }] });
  assert.ok(m);
  assert.match(m.name, /recolour/);
  assert.deepEqual(m.fn(g), grow(g));
});

test('refuses memorisation (pure noise), identity tasks and shape changes; is deterministic', () => {
  const r = lcg(9);
  const noise = () => Array.from({ length: 6 }, () => Array.from({ length: 6 }, () => Math.floor(r() * 10)));
  assert.equal(learnModel({ train: [{ input: noise(), output: noise() }, { input: noise(), output: noise() }], test: [{ input: noise() }] }, { steps: 100, seconds: 1 }), null);
  const g = grid(5, 4, [0, 1]);
  assert.equal(learnModel({ train: [{ input: g, output: g }], test: [{ input: g }] }), null);
  assert.equal(learnModel({ train: [{ input: [[1]], output: [[1, 1]] }], test: [{ input: [[1]] }] }), null);
  const train = [1, 2, 3].map((s) => { const q = grid(s, 6, [0, 0, 1, 2]); return { input: q, output: swap(q) }; });
  const a = learnModel({ train, test: [{ input: g }] }), b = learnModel({ train, test: [{ input: g }] });
  assert.deepEqual(a.fn(g), b.fn(g));
});
