// Symmetry: every rewrite of a science question must have the same answer as the original, checked
// with the canonical program and the strict calculator; families without a rewrite keep only the
// original question; the majority vote ignores missing answers and breaks ties toward the first.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { SCIENCE, SCIENCE_MAX, makeScience } from '../world/science.js';
import { programFor, programAnswer } from '../world/programs.js';
import { variants, majority } from '../world/symmetry.js';

test('every rewrite has the same answer and is a different, well-formed question', () => {
  const r = rng(31), rv = rng(32);
  const seen = {};
  for (const f of SCIENCE) for (let size = 1; size <= SCIENCE_MAX[f]; size++) for (let k = 0; k < 50; k++) {
    const t = makeScience(f, size, r);
    const vs = variants(t.q, rv);
    assert.equal(vs[0], t.q);
    assert.equal(new Set(vs).size, vs.length, 'rewrites are distinct');
    assert.ok(vs.length <= 4);
    for (const v of vs) {
      assert.ok(v.startsWith(`${f} `) && v.endsWith('=') && !v.includes('  '), v);
      assert.equal(programAnswer(f, programFor(v)), t.a, `${t.q} -> ${v}`);
    }
    seen[f] = Math.max(seen[f] || 0, vs.length);
  }
  for (const f of ['gcd', 'force', 'velocity', 'solve', 'mod', 'current', 'atoms', 'mass']) assert.ok(seen[f] >= 2, `${f} has rewrites`);
  for (const f of ['pow', 'prime', 'distance', 'energy']) assert.equal(seen[f], 1, `${f} has none`);
});

test('the majority vote', () => {
  assert.equal(majority(['3', '4', '4']), '4');
  assert.equal(majority(['3', '4']), '3');
  assert.equal(majority([null, '5', null]), '5');
  assert.equal(majority([null, undefined]), null);
  assert.equal(majority([]), null);
});
