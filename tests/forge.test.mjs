// Forge: ten more maths, physics and chemistry families with exact answers, each checked here by
// an independent evaluator.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { MASS } from '../world/science.js';
import { FORGE, FORGE_MAX, makeForge } from '../world/forge.js';

const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
const MOLECULES = { H2O: 18, CO2: 44, NaCl: 58, CH4: 16, O2: 32, NH3: 17, HCl: 36, CaO: 56, MgO: 40, H2S: 34 };

test('the forge families and molecules are listed', () => {
  assert.deepEqual(FORGE, ['lcm', 'spf', 'digits', 'binary', 'density', 'power', 'pressure', 'moles', 'percent', 'average']);
  for (const f of FORGE) assert.equal(FORGE_MAX[f], 4, f);
  for (const [m, w] of Object.entries(MOLECULES)) { // the molar masses follow from the science world's table
    const sum = [...m.matchAll(/([A-Z][a-z]?)(\d*)/g)].reduce((s, x) => s + MASS[x[1]] * (x[2] ? Number(x[2]) : 1), 0);
    assert.equal(sum, w, m);
  }
  assert.throws(() => makeForge('alchemy', 1, rng(1)), /unknown forge task/);
});

test('every forge task has an exactly correct answer at every size', () => {
  const r = rng(17);
  for (const f of FORGE) for (let size = 1; size <= 4; size++) for (let k = 0; k < 40; k++) {
    const { q, a } = makeForge(f, size, r);
    assert.match(q, /^[\x20-\x7E]+$/);
    assert.ok(q.startsWith(`${f} `) && q.endsWith('='), `${f}: ${q}`);
    assert.equal(typeof a, 'string');
    const args = q.slice(f.length + 1, -1).split(' ');
    const n = args.map(Number);
    if (f === 'lcm') { assert.ok(n[0] > 0 && n[1] > 0); assert.equal(a, String((n[0] * n[1]) / gcd(n[0], n[1]))); }
    if (f === 'spf') { assert.ok(n[0] >= 2); let d = 2; while (n[0] % d !== 0) d++; assert.equal(a, String(d)); }
    if (f === 'digits') { assert.ok(n[0] >= 0); assert.equal(a, String([...args[0]].reduce((s, c) => s + Number(c), 0))); }
    if (f === 'binary') { assert.ok(n[0] >= 0); assert.equal(a, n[0].toString(2)); }
    if (f === 'density') { assert.ok(n[1] > 0 && n[0] % n[1] === 0); assert.equal(a, String(n[0] / n[1])); } // rho = m / V
    if (f === 'power') { assert.ok(n[0] > 0 && n[1] > 0); assert.equal(a, String(n[0] * n[1])); }           // P = V I
    if (f === 'pressure') { assert.ok(n[1] > 0 && n[0] % n[1] === 0); assert.equal(a, String(n[0] / n[1])); } // p = F / A
    if (f === 'moles') { assert.ok(args[0] in MOLECULES); assert.equal(n[1] % MOLECULES[args[0]], 0); assert.equal(a, String(n[1] / MOLECULES[args[0]])); }
    if (f === 'percent') { assert.ok(n[0] >= 0 && n[0] <= 100 && (n[0] * n[1]) % 100 === 0); assert.equal(a, String((n[0] * n[1]) / 100)); }
    if (f === 'average') { assert.ok(n.length >= 2); const s = n.reduce((x, y) => x + y, 0); assert.equal(s % n.length, 0); assert.equal(a, String(s / n.length)); }
    for (const x of n) if (!Number.isNaN(x)) assert.ok(Number.isSafeInteger(x), q);
  }
});

test('larger sizes make harder tasks, and the generator is deterministic', () => {
  for (const f of FORGE) {
    const r1 = rng(3), r2 = rng(3);
    let small = 0, big = 0;
    for (let k = 0; k < 200; k++) { small += makeForge(f, 1, r1).q.length; big += makeForge(f, 4, r2).q.length; }
    assert.ok(big > small, f);
    assert.deepEqual(makeForge(f, 2, rng(9)), makeForge(f, 2, rng(9)));
  }
  assert.deepEqual(makeForge('lcm', 9, rng(4)), makeForge('lcm', 4, rng(4))); // sizes clamp to 1..4
  assert.deepEqual(makeForge('lcm', 0, rng(4)), makeForge('lcm', 1, rng(4)));
});

test('answers vary: no family answers the same thing most of the time', () => {
  const r = rng(23);
  for (const f of FORGE) {
    const counts = {};
    for (let k = 0; k < 200; k++) { const { a } = makeForge(f, 2, r); counts[a] = (counts[a] || 0) + 1; }
    assert.ok(Math.max(...Object.values(counts)) < 100, `${f}: ${JSON.stringify(counts).slice(0, 80)}`);
  }
});

test('the forge never uses Math.random', () => {
  const real = Math.random;
  Math.random = () => { throw new Error('Math.random used'); };
  try { for (const f of FORGE) makeForge(f, 3, rng(1)); } finally { Math.random = real; }
});
