import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { BEYOND, SCIENCE_BEYOND, MASS, makeScienceBeyond, makeScienceLarger } from '../world/science.js';

// an independent formula reader: a stack of groups
function count(f) {
  const stack = [{}];
  let i = 0;
  const num = () => { let d = ''; while (/\d/.test(f[i] || '')) d += f[i++]; return d ? Number(d) : 1; };
  while (i < f.length) {
    if (f[i] === '(') { stack.push({}); i++; }
    else if (f[i] === ')') { i++; const k = num(), g = stack.pop(), top = stack.at(-1); for (const e in g) top[e] = (top[e] || 0) + g[e] * k; }
    else { let e = f[i++]; if (/[a-z]/.test(f[i] || '')) e += f[i++]; const k = num(), top = stack.at(-1); top[e] = (top[e] || 0) + k; }
  }
  return stack[0];
}
const groups = (f) => f.replace(/\([^()]*\)\d*/g, 'G').match(/G|[A-Z][a-z]?/g).length;

test('beyond sizes answer exactly, up to 16', () => {
  const r = rng(7);
  for (const fam of BEYOND) for (let size = 9; size <= SCIENCE_BEYOND; size++) for (let k = 0; k < 30; k++) {
    const { q, a } = makeScienceBeyond(fam, size, r);
    const parts = q.slice(fam.length + 1, -1).split(' '), n = parts.map(Number);
    let want;
    if (fam === 'velocity') want = n[0] + n[1] * n[2];
    else if (fam === 'distance') want = n[0] * n[2] + (n[1] * n[2] * n[2]) / 2;
    else if (fam === 'current') want = n[0] / n[1];
    else if (fam === 'force') want = n[0] * n[1];
    else if (fam === 'energy') want = (n[0] * n[1] * n[1]) / 2;
    else if (fam === 'atoms') { want = count(parts[1])[parts[0]] || 0; assert.equal(groups(parts[1]), size); }
    else { want = Object.entries(count(parts[0])).reduce((t, [e, c]) => t + MASS[e] * c, 0); assert.equal(groups(parts[0]), size); }
    assert.ok(Number.isSafeInteger(want), q);
    assert.equal(a, String(want), q);
  }
});

test('beyond refuses number families and clamps above 16', () => {
  assert.throws(() => makeScienceBeyond('gcd', 10, rng(1)));
  const { q } = makeScienceBeyond('mass', 40, rng(3));
  assert.equal(groups(q.slice(5, -1)), SCIENCE_BEYOND);
});

test('the sealed generator is unchanged: size 8 stays the top', () => {
  const { q } = makeScienceLarger('mass', 12, rng(3));
  assert.equal(groups(q.slice(5, -1)), 8);
});
