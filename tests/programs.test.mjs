// Programs: a science answer can be written as a short program that a strict calculator runs. The
// canonical program for every task must give the task's (independently checked) answer, at the
// practised sizes and at the larger ones; the calculator must refuse anything that is not a valid,
// exact, bounded whole-number program.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { SCIENCE, SCIENCE_MAX, SCIENCE_LARGEST, makeScience, makeScienceLarger } from '../world/science.js';
import { runProgram, programAnswer, programFor, PROGRAM_MAX } from '../world/programs.js';

test('the calculator follows the usual order of operations', () => {
  const cases = [['7', 7], ['2+3*4', 14], ['(2+3)*4', 20], ['10-4-3', 3], ['2^3^2', 512], ['-2^2', -4], ['(-2)^2', 4],
    ['17%5', 2], ['12/4/3', 1], ['3--2', 5], ['g(12,18)', 6], ['g(0,7)', 7], ['p(97)', 1], ['p(1)', 0], ['p(91)', 0],
    ['2*3*3/2', 9], ['(7-(-5))/(-3)', -4], ['0', 0], ['5^0', 1], ['1+2*3*2/4', 4]];
  for (const [src, v] of cases) assert.equal(runProgram(src), v, src);
});

test('the calculator refuses invalid, inexact or unbounded programs', () => {
  const bad = ['', '1+', '(1', '1)', '7/2', '1/0', '5%0', '(-5)%3', '2^-1', '2^65', '2^60*16', 'g(0,0)', 'g(1)', 'p(1,2)',
    'x', '1 + 2', 'alert(1)', 'g(1,2', '1e5', '0x10', '9999999999999999', '99999999*99999999*99', '()', '--', 'p(1000000000001)',
    '1'.repeat(PROGRAM_MAX + 1), null, undefined, 12];
  for (const src of bad) assert.equal(runProgram(src), null, String(src));
  assert.equal(programAnswer('prime', '5'), null);       // a prime answer must come from 0 or 1
  assert.equal(programAnswer('prime', 'p(13)'), 'yes');
  assert.equal(programAnswer('prime', '0'), 'no');
  assert.equal(programAnswer('force', '3*4'), '12');
});

test('the canonical program gives the right answer for every family and size, larger ones included', () => {
  const r = rng(21);
  let longest = 0;
  for (const f of SCIENCE) for (let size = 1; size <= SCIENCE_LARGEST; size++) for (let k = 0; k < 60; k++) {
    const t = size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r);
    const prog = programFor(t.q);
    assert.match(prog, /^[0-9+\-*/%^(),gp]+$/, `${t.q} -> ${prog}`);
    assert.equal(programAnswer(f, prog), t.a, `${t.q} -> ${prog}`);
    longest = Math.max(longest, prog.length);
  }
  assert.ok(longest <= PROGRAM_MAX, `longest program ${longest}`);
});

test('the larger generator really makes larger problems, and the practised one is unchanged', () => {
  const a = makeScience('mass', 9, rng(3)), b = makeScience('mass', 4, rng(3));
  assert.deepEqual(a, b); // the practised generator still stops at its maximum size
  const len = (gen, size) => { const r = rng(5); let s = 0; for (let k = 0; k < 200; k++) s += gen('mass', size, r).q.length; return s; };
  assert.ok(len(makeScienceLarger, 8) > 1.5 * len(makeScience, 4));
  assert.throws(() => makeScienceLarger('alchemy', 5, rng(1)));
});
