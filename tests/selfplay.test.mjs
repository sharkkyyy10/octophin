// Self-play: tasks with exact answers, and the Goldilocks controller that keeps each family's
// difficulty where the solver succeeds about half the time.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { FAMILIES, MAX_LEVEL, makeTask, line, Goldilocks } from '../world/selfplay.js';

test('every family produces tasks with exactly correct answers at every level', () => {
  const r = rng(1);
  assert.deepEqual(FAMILIES, ['add', 'reverse', 'sort', 'count']);
  for (const f of FAMILIES) for (let level = 1; level <= MAX_LEVEL[f]; level++) for (let k = 0; k < 20; k++) {
    const t = makeTask(f, level, r);
    assert.ok(t.q.endsWith('='), t.q);
    if (f === 'add') {
      const [x, y] = t.q.slice(0, -1).split('+');
      assert.equal(x.length, level); assert.equal(y.length, level);
      assert.equal(t.a, String(BigInt(x) + BigInt(y)));
    }
    if (f === 'reverse') { const s = t.q.slice(4, -1); assert.equal(s.length, level); assert.match(s, /^[a-z]+$/); assert.equal(t.a, [...s].reverse().join('')); }
    if (f === 'sort') { const s = t.q.slice(5, -1); assert.equal(s.length, level); assert.match(s, /^[0-9]+$/); assert.equal(t.a, [...s].sort().join('')); }
    if (f === 'count') { const s = t.q.slice(6, -1); assert.equal(s.length, level); assert.match(s, /^[xo]+$/); assert.equal(t.a, String([...s].filter((c) => c === 'x').length)); }
    assert.equal(line(t), `${t.q}${t.a}\n`);
  }
  assert.throws(() => makeTask('juggle', 1, r));
});

test('numbers never start with a zero, and tasks are deterministic for one seed', () => {
  const r = rng(2);
  for (let k = 0; k < 300; k++) { const [x, y] = makeTask('add', 5, r).q.slice(0, -1).split('+'); assert.notEqual(x[0], '0'); assert.notEqual(y[0], '0'); }
  for (const f of FAMILIES) assert.deepEqual(makeTask(f, 6, rng(9)), makeTask(f, 6, rng(9)), `${f} is not deterministic`);
});

test('the controller climbs after successes, falls back after failures, and stays in bounds', () => {
  const g = new Goldilocks(FAMILIES);
  assert.equal(g.level('add'), 1);
  for (let i = 0; i < 400; i++) g.record('add', g.level('add'), true);
  assert.ok(g.level('add') > 3, `level only reached ${g.level('add')}`);
  assert.ok(g.level('add') <= MAX_LEVEL.add);
  const high = g.level('add');
  for (let i = 0; i < 200; i++) g.record('add', g.level('add'), false);
  assert.ok(g.level('add') < high);
  for (let i = 0; i < 2000; i++) g.record('add', g.level('add'), false);
  assert.equal(g.level('add'), 1);
  assert.equal(g.level('sort'), 1, 'families are independent');
});

test('records at a level other than the current one do not move the controller', () => {
  const g = new Goldilocks(FAMILIES);
  for (let i = 0; i < 100; i++) g.record('count', 7, true);
  assert.equal(g.level('count'), 1);
});

test('pick returns a known family at a level no higher than its current level', () => {
  const g = new Goldilocks(FAMILIES), r = rng(3);
  for (let i = 0; i < 300; i++) g.record('reverse', g.level('reverse'), true);
  const seen = new Set();
  for (let i = 0; i < 500; i++) {
    const { family, level } = g.pick(r);
    assert.ok(FAMILIES.includes(family));
    assert.ok(level >= 1 && level <= g.level(family));
    seen.add(family);
  }
  assert.equal(seen.size, 4);
});
