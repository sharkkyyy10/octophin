// Programs: a science answer can be written as a short program that a strict calculator runs. The
// canonical program for every task must give the task's (independently checked) answer, at the
// practised sizes and at the larger ones; the calculator must refuse anything that is not a valid,
// exact, bounded whole-number program.
import test from 'node:test';
import { performance } from 'node:perf_hooks';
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

test('edge cases: no negative zero, no negative primes, no leading zeros, safe-integer bounds', () => {
  for (const src of ['0*(-1)', '(-1)*0', '(0*(-1))^1', '(0*(-1))%3', '(0*(-1))-0', '0/(-1)', '-0']) assert.ok(Object.is(runProgram(src), 0), src);
  for (const src of ['p(-5)', 'p(-1)', '007', '01+2', 'g(-6,4)', '5%(-3)', '0/0', '1++2', '1**2', '2^^3', '+1', 'p()', 'g', 'p',
    '1g(1,2)', '(1)(2)', '1(2)', 'g(1,2,3)', 'g(,)', '1\n', '9007199254740992', '2^53', '900719925474099*10+2', '-(900719925474099*10+2)']) assert.equal(runProgram(src), null, src);
  const ok = [['9007199254740991', 9007199254740991], ['2^52-1+2^52', 2 ** 53 - 1], ['0^0', 1], ['(-2)^3', -8], ['1^64', 1], ['g(7,0)', 7],
    ['g(g(12,18),g(18,24))', 6], ['0%5', 0], ['(-6)/2', -3], ['6/(-2)', -3], ['1*-2', -2], ['p(2)', 1], ['p(0)', 0], ['p(10000000019)', null], ['p(9999999967)', 1],
    ['10', 10], ['0', 0], ['('.repeat(90) + '1' + ')'.repeat(90), 1], ['-'.repeat(150) + '1', 1]];
  for (const [src, v] of ok) assert.equal(runProgram(src), v, src);
  assert.equal(programAnswer('prime', '1'), 'yes');
  assert.equal(programAnswer('prime', '-1'), null);
  assert.equal(runProgram('9'.repeat(16)), null); // 9999999999999999 is above the largest safe integer
  assert.equal(runProgram('1'.repeat(16)), 1111111111111111);
  assert.equal(runProgram('9'.repeat(PROGRAM_MAX)), null);
});

test('the slowest program the calculator accepts still runs quickly', () => {
  const src = Array(13).fill('p(9999999967)').join('+'); // a prime near the largest p() accepts, as often as fits
  assert.ok(src.length <= PROGRAM_MAX);
  const t = performance.now();
  assert.equal(runProgram(src), 13);
  assert.ok(performance.now() - t < 500, 'calculator too slow');
});

test('the calculator agrees with exact big-integer arithmetic on random programs', () => {
  const r = rng(99);
  const pick = (n) => Math.floor(r() * n);
  // build random expressions and evaluate them independently with BigInt
  function make(depth) {
    if (depth === 0 || r() < 0.3) { const n = BigInt(pick(2000)); return [String(n), n]; }
    const [as, av] = make(depth - 1), [bs, bv] = make(depth - 1);
    const op = pick(5);
    if (av === null || (bv === null && op !== 4)) return [op === 4 ? `(-${as})` : `(${as}+${bs})`, null];
    switch (op) {
      case 0: return [`(${as}+${bs})`, av + bv];
      case 1: return [`(${as}-${bs})`, av - bv];
      case 2: return [`(${as}*${bs})`, av * bv];
      case 3: return bv !== 0n && av % bv === 0n ? [`(${as}/${bs})`, av / bv] : [`(${as}/${bs})`, null];
      default: return [`(-${as})`, -av];
    }
  }
  const MAX = BigInt(Number.MAX_SAFE_INTEGER);
  let valid = 0;
  for (let k = 0; k < 3000; k++) {
    const [src, v] = make(4);
    if (src.length > PROGRAM_MAX) continue;
    const got = runProgram(src);
    // intermediate overflow can make the calculator refuse even if the end value is safe, so a
    // refusal is allowed when the exact value is in range; a wrong number never is
    if (v === null || v > MAX || v < -MAX) assert.ok(got === null || BigInt(got) === v, src);
    else { assert.ok(got === null || BigInt(got) === v, `${src}: ${got} vs ${v}`); if (got !== null) valid++; }
  }
  assert.ok(valid > 1500, `only ${valid} random programs were checked`);
});

test('bad questions are refused, and practised questions with their programs fit a 128-character window', () => {
  assert.throws(() => programFor('alchemy 1='));
  assert.throws(() => programFor('force 3 4'));
  assert.throws(() => programFor('mass He='));
  assert.throws(() => programFor('mass ='));
  assert.equal(programFor('atoms O H2='), '0');
  assert.equal(programFor('mass H2O='), '1*2+16');
  assert.equal(programFor('mass (OH)2='), '16*2+1*2');
  assert.equal(programFor('solve -3 -5 7='), '(7-(-5))/(-3)');
  const r = rng(8);
  for (const f of SCIENCE) for (let size = 1; size <= SCIENCE_MAX[f]; size++) for (let k = 0; k < 100; k++) {
    const t = makeScience(f, size, r);
    assert.ok(t.q.length + programFor(t.q).length + 1 <= 128, `${t.q}${programFor(t.q)}`);
  }
});

test('every family can make larger problems', () => {
  for (const f of SCIENCE) {
    const r1 = rng(4), r2 = rng(4);
    let small = 0, big = 0;
    for (let k = 0; k < 100; k++) { small += makeScience(f, SCIENCE_MAX[f], r1).q.length; big += makeScienceLarger(f, SCIENCE_LARGEST, r2).q.length; }
    assert.ok(big > small, f);
  }
});

test('variable binding: $k is the question\'s k-th number, and the laws give every answer at every size', async () => {
  const { boundProgramFor, questionNumbers } = await import('../world/programs.js');
  assert.equal(runProgram('$1*$2', [3, 4]), 12);
  assert.equal(runProgram('($3-$2)/$1', [-3, -5, 7]), -4);
  assert.equal(runProgram('$1+1', []), null);          // nothing bound
  assert.equal(runProgram('$3', [1, 2]), null);
  assert.equal(runProgram('$1', [NaN]), null);         // a formula cannot be bound
  assert.equal(runProgram('$0', [1]), null);
  assert.equal(runProgram('$', [1]), null);
  assert.equal(runProgram('$12', [1, 2]), null);       // $1 then a stray digit
  assert.equal(runProgram('$1', 'abc'), null);
  assert.equal(runProgram('$1$2', [1, 2]), null);
  assert.deepEqual(questionNumbers('solve -3 -5 7='), [-3, -5, 7]);
  assert.ok(questionNumbers('atoms O H2O=').every(Number.isNaN));
  const r = rng(41);
  for (const f of SCIENCE) for (let size = 1; size <= SCIENCE_LARGEST; size++) for (let k = 0; k < 40; k++) {
    const t = size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r);
    const prog = boundProgramFor(t.q);
    assert.equal(programAnswer(f, prog, questionNumbers(t.q)), t.a, `${t.q} -> ${prog}`);
    if (!['atoms', 'mass'].includes(f)) assert.ok(!/\d{2}/.test(prog.replace(/\$\d/g, '')), `${prog} copies no numbers`);
  }
});

test('binding every number: chemistry points at the formula counts, and every answer is right', async () => {
  const { bindAllProgramFor, questionRuns, questionNumbers } = await import('../world/programs.js');
  assert.deepEqual(questionRuns('mass H2(CO2)3='), [2, 2, 3]);
  assert.deepEqual(questionRuns('atoms O NaCl='), []);
  assert.deepEqual(questionRuns('solve -3 -5 7='), [-3, -5, 7]);
  assert.equal(bindAllProgramFor('mass H2(CO2)3='), '1*$1+12*$3+16*$2*$3');
  assert.equal(bindAllProgramFor('atoms O H2(CO2)3='), '$2*$3');
  assert.equal(bindAllProgramFor('atoms O NaCl='), '0');
  assert.equal(bindAllProgramFor('mass NaCl='), '23+35');
  assert.equal(bindAllProgramFor('force 3 4='), '$1*$2');
  assert.throws(() => bindAllProgramFor('mass He='));
  assert.equal(runProgram('$10+$2', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 12);
  assert.equal(runProgram('$100', Array(100).fill(1)), null); // at most two digits
  assert.equal(runProgram('$01', [1]), null);
  const r = rng(43);
  let longest = 0;
  for (const f of SCIENCE) for (let size = 1; size <= SCIENCE_LARGEST; size++) for (let k = 0; k < 60; k++) {
    const t = size <= SCIENCE_MAX[f] ? makeScience(f, size, r) : makeScienceLarger(f, size, r);
    const prog = bindAllProgramFor(t.q);
    assert.equal(programAnswer(f, prog, questionRuns(t.q)), t.a, `${t.q} -> ${prog}`);
    if (!['atoms', 'mass'].includes(f)) assert.deepEqual(questionRuns(t.q), questionNumbers(t.q));
    longest = Math.max(longest, prog.length);
  }
  assert.ok(longest <= PROGRAM_MAX, `longest ${longest}`);
});
