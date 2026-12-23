// The Shannon scoreboard: the creature's bits per character on its secret exam-B text against
// the best general-purpose compressors built into Node, each given the training text as context
// (the creature learned from it too), so every contestant pays only for the exam text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { compressedBits, conditionalBpc, spansText, scoreboard } from '../experiments/shannon.mjs';

const prose = 'Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do. ';

test('compressed size is measured in bits, and Brotli beats deflate on long text', () => {
  const text = prose.repeat(200);
  const d = compressedBits(text, 'deflate'), b = compressedBits(text, 'brotli');
  assert.ok(Number.isInteger(d) && d > 0 && d % 8 === 0);
  assert.ok(b > 0 && b < text.length * 8);
  assert.ok(b <= d, `brotli ${b} should not lose to deflate ${d} here`);
  assert.throws(() => compressedBits(text, 'zip'));
});

test('conditional cost is small when the context already holds the text, and large for noise', () => {
  const seen = conditionalBpc(prose.repeat(50), prose.repeat(3), 'brotli');
  let s = 7;
  const noise = Array.from({ length: 3000 }, () => { s = (s * 1103515245 + 12345) % 2147483648; return String.fromCharCode(33 + (s % 90)); }).join('');
  const fresh = conditionalBpc(prose.repeat(50), noise, 'brotli');
  assert.ok(seen < 0.5, `repeated text should cost little given its context (${seen})`);
  assert.ok(fresh > 5, `random characters cannot be compressed much (${fresh})`);
});

test('spans are cut from the text and joined with a newline', () => {
  assert.equal(spansText('abcdefghij', [[0, 3], [5, 7]]), 'abc\nfg');
  assert.equal(spansText('abc', []), '');
});

test('the scoreboard ranks the contestants and says whom the creature beats', () => {
  const r = scoreboard({ trainText: prose.repeat(100), examText: prose.repeat(5), creatureBpc: 0.01 });
  assert.equal(r.examChars, prose.length * 5);
  assert.equal(r.creatureBpc, 0.01);
  assert.ok(r.deflate > 0 && r.brotli >= 0);
  assert.deepEqual(r.beats, { deflate: 0.01 < r.deflate, brotli: 0.01 < r.brotli });
  assert.equal(r.best, ['creature', 'deflate', 'brotli'].reduce((a, b) => ([r.creatureBpc, r.deflate, r.brotli][['creature', 'deflate', 'brotli'].indexOf(b)] < [r.creatureBpc, r.deflate, r.brotli][['creature', 'deflate', 'brotli'].indexOf(a)] ? b : a)));
  const lose = scoreboard({ trainText: prose.repeat(100), examText: prose.repeat(5), creatureBpc: 9 });
  assert.deepEqual(lose.beats, { deflate: false, brotli: false });
  assert.notEqual(lose.best, 'creature');
});
