// Structures: symbolic and structured worlds with exact answers, checked here by independent
// evaluators (arithmetic, logic, bracket matching, folder trees, JSON paths, tables).
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { STRUCTURES, MAX_SIZE, makeStructure } from '../world/structures.js';

function evalArith(s) { // + - * on single digits, * before + and -, left to right
  const t = s.match(/\d|[+\-*]/g);
  const terms = [];
  let cur = Number(t[0]), sign = 1;
  for (let i = 1; i < t.length; i += 2) {
    const op = t[i], v = Number(t[i + 1]);
    if (op === '*') cur *= v;
    else { terms.push(sign * cur); sign = op === '+' ? 1 : -1; cur = v; }
  }
  terms.push(sign * cur);
  return terms.reduce((x, y) => x + y, 0);
}
function evalBool(s) { // ! before & before |, symbols T and F
  const ors = s.split('|');
  return ors.some((o) => o.split('&').every((a) => { let v = a.replace(/!/g, ''); let neg = (a.match(/!/g) || []).length % 2 === 1; const val = v === 'T'; return neg ? !val : val; }));
}
function balanced(s) {
  const pair = { ')': '(', ']': '[', '}': '{' }, st = [];
  for (const c of s) { if ('([{'.includes(c)) st.push(c); else if (st.pop() !== pair[c]) return false; }
  return st.length === 0;
}

test('the six structures are listed with their sizes', () => {
  assert.deepEqual(STRUCTURES, ['calc', 'bool', 'bal', 'tree', 'json', 'sum']);
  for (const f of STRUCTURES) assert.ok(Number.isInteger(MAX_SIZE[f]) && MAX_SIZE[f] >= 3);
  assert.throws(() => makeStructure('poem', 1, rng(1)));
});

test('every structure gives exactly correct answers at every size', () => {
  const r = rng(7);
  for (const f of STRUCTURES) for (let size = 1; size <= MAX_SIZE[f]; size++) for (let k = 0; k < 15; k++) {
    const { q, a } = makeStructure(f, size, r);
    assert.ok(q.endsWith('=') && typeof a === 'string' && a.length > 0, `${f}: ${q} -> ${a}`);
    assert.match(q, /^[\x20-\x7E]+$/, 'printable ASCII only');
    const body = q.slice(q.indexOf(' ') + 1, -1);
    if (f === 'calc') { assert.equal((body.match(/[+\-*]/g) || []).length, size); assert.equal(a, String(evalArith(body))); }
    if (f === 'bool') { assert.equal((body.match(/[&|]/g) || []).length, size); assert.equal(a, evalBool(body) ? 'T' : 'F'); }
    if (f === 'bal') { assert.equal(body.length, 2 * size); assert.equal(a, balanced(body) ? 'yes' : 'no'); }
    if (f === 'tree') {
      const [paths, folder] = body.split(' ? ');
      const files = paths.split(' ');
      assert.equal(files.length, size + 1);
      assert.ok(files.every((p) => /^[a-z]+(\/[a-z]+)*\.txt$/.test(p)));
      assert.equal(a, String(files.filter((p) => p.startsWith(`${folder}/`)).length));
    }
    if (f === 'json') {
      const [obj, path] = body.split(' ? ');
      let v = JSON.parse(obj);
      for (const key of path.split('.')) v = v[key];
      assert.equal(a, String(v));
    }
    if (f === 'sum') {
      const [rows, col] = body.split(' ? ');
      const grid = rows.split(';').map((r2) => r2.split(',').map(Number));
      assert.equal(grid.length, size + 1);
      const c = Number(col.slice(3));
      assert.equal(a, String(grid.reduce((t, row) => t + row[c], 0)));
    }
  }
});

test('both answers occur: some bracket strings balance and some do not, some formulas are true and some false', () => {
  const r = rng(3), seen = { yes: 0, no: 0, T: 0, F: 0 };
  for (let k = 0; k < 400; k++) { seen[makeStructure('bal', 3, r).a]++; seen[makeStructure('bool', 3, r).a]++; }
  for (const key of Object.keys(seen)) assert.ok(seen[key] > 60, `${key} appeared only ${seen[key]} times`);
});

test('structures are deterministic for one seed', () => {
  for (const f of STRUCTURES) assert.deepEqual(makeStructure(f, 3, rng(11)), makeStructure(f, 3, rng(11)));
});
