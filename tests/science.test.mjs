// Science: maths, physics and chemistry tasks with exact integer (or yes/no) answers, each checked
// here by an independent evaluator. Physics and chemistry use whole-number quantities and the
// integer atomic masses listed below, so every answer is exact.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { SCIENCE, SCIENCE_MAX, MASS, makeScience } from '../world/science.js';

const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
const isPrime = (n) => { if (n < 2) return false; for (let d = 2; d * d <= n; d++) if (n % d === 0) return false; return true; };
// independent formula parser: element symbols, counts, and one level of parentheses
function countAtoms(formula) {
  const out = {};
  const add = (el, n) => { out[el] = (out[el] || 0) + n; };
  const re = /\(([^()]*)\)(\d*)|([A-Z][a-z]?)(\d*)/g;
  let m, seen = '';
  while ((m = re.exec(formula))) {
    seen += m[0];
    if (m[1] !== undefined) {
      const mult = m[2] ? Number(m[2]) : 1;
      for (const [el, n] of Object.entries(countAtoms(m[1]))) add(el, n * mult);
    } else add(m[3], m[4] ? Number(m[4]) : 1);
  }
  assert.equal(seen, formula, `formula ${formula} has characters the parser did not read`);
  return out;
}

const EXPECTED = ['gcd', 'mod', 'prime', 'pow', 'solve', 'velocity', 'distance', 'current', 'force', 'energy', 'atoms', 'mass'];

test('the science families, their sizes and the atomic masses are listed', () => {
  assert.deepEqual(SCIENCE, EXPECTED);
  for (const f of SCIENCE) assert.ok(Number.isInteger(SCIENCE_MAX[f]) && SCIENCE_MAX[f] >= 3, f);
  assert.deepEqual(MASS, { H: 1, C: 12, N: 14, O: 16, Na: 23, Mg: 24, Al: 27, S: 32, Cl: 35, K: 39, Ca: 40, Fe: 56 });
  assert.throws(() => makeScience('alchemy', 1, rng(1)));
});

test('every science task has an exactly correct answer at every size', () => {
  const r = rng(13);
  for (const f of SCIENCE) for (let size = 1; size <= SCIENCE_MAX[f]; size++) for (let k = 0; k < 25; k++) {
    const { q, a } = makeScience(f, size, r);
    assert.match(q, /^[\x20-\x7E]+$/);
    assert.ok(q.startsWith(`${f} `) && q.endsWith('='), `${f}: ${q}`);
    assert.ok(typeof a === 'string' && a.length > 0);
    const args = q.slice(f.length + 1, -1).split(' ');
    const n = args.map(Number);
    if (f === 'gcd') { assert.ok(n[0] > 0 && n[1] > 0); assert.equal(a, String(gcd(n[0], n[1]))); }
    if (f === 'mod') { assert.ok(n[1] > 0); assert.equal(a, String(n[0] % n[1])); }
    if (f === 'prime') assert.equal(a, isPrime(n[0]) ? 'yes' : 'no');
    if (f === 'pow') { assert.ok(n[1] >= 0); assert.equal(a, String(n[0] ** n[1])); }
    if (f === 'solve') { // solve a*x+b=c for integer x: q is 'solve a b c='
      assert.ok(n[0] !== 0);
      assert.equal(n[0] * Number(a) + n[1], n[2]);
    }
    if (f === 'velocity') assert.equal(a, String(n[0] + n[1] * n[2])); // v = u + a t
    if (f === 'distance') { assert.equal((n[1] * n[2] * n[2]) % 2, 0); assert.equal(a, String(n[0] * n[2] + (n[1] * n[2] * n[2]) / 2)); } // s = u t + a t^2 / 2
    if (f === 'current') { assert.ok(n[1] > 0 && n[0] % n[1] === 0); assert.equal(a, String(n[0] / n[1])); } // I = V / R
    if (f === 'force') assert.equal(a, String(n[0] * n[1])); // F = m a
    if (f === 'energy') { assert.equal((n[0] * n[1] * n[1]) % 2, 0); assert.equal(a, String((n[0] * n[1] * n[1]) / 2)); } // E = m v^2 / 2
    if (f === 'atoms') { const [el, formula] = args; assert.ok(el in MASS); assert.equal(a, String(countAtoms(formula)[el] || 0)); }
    if (f === 'mass') { const c = countAtoms(args[0]); assert.ok(Object.keys(c).every((el) => el in MASS)); assert.equal(a, String(Object.entries(c).reduce((t, [el, k]) => t + MASS[el] * k, 0))); }
  }
});

test('size makes tasks harder: larger sizes use larger numbers or longer formulas', () => {
  const r = rng(21);
  for (const f of SCIENCE) {
    const len = (size) => { let t = 0; for (let k = 0; k < 60; k++) t += makeScience(f, size, r).q.length; return t; };
    assert.ok(len(SCIENCE_MAX[f]) > len(1), `${f} does not grow with size`);
  }
});

test('both answers occur for prime, and science tasks are deterministic for one seed', () => {
  const r = rng(5), seen = { yes: 0, no: 0 };
  for (let k = 0; k < 400; k++) seen[makeScience('prime', 2, r).a]++;
  assert.ok(seen.yes > 80 && seen.no > 80, JSON.stringify(seen));
  for (const f of SCIENCE) assert.deepEqual(makeScience(f, 3, rng(11)), makeScience(f, 3, rng(11)));
});
