// Scratchpads: the same structured tasks with the work shown, one reduction per step, so a creature
// can learn arithmetic as a chain of small exact steps instead of one leap.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { makeStructure } from '../world/structures.js';
import { WORKED, withWork } from '../world/scratchpad.js';

// independent evaluator for integers (possibly multi-digit or negative) with + - *, * first
function evalExpr(s) {
  const toks = [];
  for (let i = 0; i < s.length;) {
    const c = s[i];
    const signPos = c === '-' && (toks.length === 0 || typeof toks.at(-1) === 'string');
    if (/\d/.test(c) || signPos) { let j = i + 1; while (j < s.length && /\d/.test(s[j])) j++; toks.push(Number(s.slice(i, j))); i = j; }
    else { assert.ok('+-*'.includes(c), `bad character ${c} in ${s}`); toks.push(c); i++; }
  }
  const terms = [];
  let cur = toks[0], sign = 1;
  for (let i = 1; i < toks.length; i += 2) {
    const op = toks[i], v = toks[i + 1];
    if (op === '*') cur *= v; else { terms.push(sign * cur); sign = op === '+' ? 1 : -1; cur = v; }
  }
  terms.push(sign * cur);
  return terms.reduce((x, y) => x + y, 0);
}
const opCount = (s) => { let n = 0; for (let i = 1; i < s.length; i++) if ('+*'.includes(s[i]) || (s[i] === '-' && /\d/.test(s[i - 1]))) n++; return n; };

test('worked families are listed', () => {
  assert.deepEqual(WORKED, ['calc', 'sum']);
  assert.throws(() => withWork('bal', 2, rng(1)));
});

test('the question and final answer are exactly those of the plain task for the same seed', () => {
  for (const f of WORKED) for (let size = 1; size <= 6; size++) {
    const plain = makeStructure(f, size, rng(40 + size)), w = withWork(f, size, rng(40 + size));
    assert.equal(w.q, plain.q);
    assert.equal(w.answer, plain.a);
    assert.equal(w.a.split('|').at(-1), plain.a, 'the work ends in the answer');
  }
});

test('calc work reduces exactly one operation per step and every step keeps the value', () => {
  const r = rng(7);
  for (let size = 1; size <= 6; size++) for (let k = 0; k < 40; k++) {
    const w = withWork('calc', size, r), expr = w.q.slice(5, -1), steps = w.a.split('|');
    assert.equal(steps.length, size, `${w.q} -> ${w.a}`);
    let prev = expr;
    for (const s of steps) {
      assert.match(s, /^-?\d+([+\-*]-?\d+)*$/, `bad step ${s}`);
      assert.equal(opCount(s), opCount(prev) - 1, `${prev} -> ${s} should remove one operation`);
      assert.equal(evalExpr(s), evalExpr(expr), `${prev} -> ${s} changed the value`);
      prev = s;
    }
    // each step is exactly one reduction: the leftmost '*' while any remains, else the leftmost + or -
    let cur = expr;
    for (const s of steps) { cur = reduceOnce(cur); assert.equal(s, cur, `${w.q}: expected step ${cur}, got ${s}`); }
  }
});

function reduceOnce(s) {
  const t = s.match(/^-?\d+|[+\-*]|\d+/g); // a leading minus belongs to the first number
  let i = t.indexOf('*');
  if (i < 0) i = 1;
  const x = Number(t[i - 1]), y = Number(t[i + 1]), v = t[i] === '*' ? x * y : t[i] === '+' ? x + y : x - y;
  return [...t.slice(0, i - 1), String(v), ...t.slice(i + 2)].join('');
}

test('sum work is the running total of the chosen column', () => {
  const r = rng(9);
  for (let size = 1; size <= 5; size++) for (let k = 0; k < 40; k++) {
    const w = withWork('sum', size, r);
    const [rows, col] = w.q.slice(4, -1).split(' ? ');
    const c = Number(col.slice(3)), vals = rows.split(';').map((x) => Number(x.split(',')[c]));
    let t = 0;
    assert.deepEqual(w.a.split('|').map(Number), vals.map((v) => (t += v)));
  }
});

test('worked tasks are printable and deterministic', () => {
  for (const f of WORKED) {
    const w = withWork(f, 4, rng(3));
    assert.match(w.q + w.a, /^[\x20-\x7E]+$/);
    assert.deepEqual(w, withWork(f, 4, rng(3)));
  }
});
