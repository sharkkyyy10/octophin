// The secret exam split: deterministic for one key, different for another, exactly the
// configured size, disjoint from training, and never leaked into what browsers learn from.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../brain/brain.js';
import { splitStage, lessonText, scoredStages, BLOCK, N_CTX } from '../ci/common.mjs';

const r = B.rng(42);
const words = ['sea', 'arm', 'night', 'wave', 'light', 'stone', 'dream', 'tide', 'salt', 'moon'];
const text = Array.from({ length: 30000 }, () => words[Math.floor(r() * words.length)]).join(' ');
const tokens = B.encode(text);
const KEY = 'k'.repeat(40);

const inRanges = (p, ranges) => ranges.some(([s, e]) => p >= s && p < e);
const blockOf = (p) => Math.floor(p / BLOCK);

test('same key gives the same exams; another key gives different ones', () => {
  const a = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500 });
  const b = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500 });
  const c = splitStage('t', tokens, { key: 'x'.repeat(40), holdout: 0.15, count: 500 });
  assert.deepEqual(a.examA, b.examA);
  assert.notDeepEqual(new Set(a.examA.map(blockOf)), new Set(c.examA.map(blockOf)));
});

test('held-out size is exactly the configured fraction of blocks', () => {
  const s = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500 });
  const blocks = Math.ceil(tokens.length / BLOCK);
  const heldBlocks = Math.round(blocks * 0.15);
  assert.ok(Math.abs(s.heldChars - heldBlocks * BLOCK) <= BLOCK);
});

test('exam positions and their whole context lie inside held-out blocks, never in training', () => {
  const s = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 2000 });
  for (const p of [...s.examA, ...s.examB]) {
    assert.ok(!inRanges(p, s.train), `exam position ${p} is in a training block`);
    assert.equal(blockOf(p - N_CTX), blockOf(p), 'exam context crosses a block boundary');
  }
  const aBlocks = new Set(s.examA.map(blockOf)), bBlocks = new Set(s.examB.map(blockOf));
  for (const blk of aBlocks) assert.ok(!bBlocks.has(blk), 'exams A and B share a block');
});

test('the browser lesson contains no exam block', () => {
  const s = splitStage('t', tokens, { key: KEY, holdout: 0.15, count: 500 });
  const lesson = lessonText({ ...s, tokens }, 10_000_000, B.rng(1));
  const heldBlocks = new Set([...s.examA, ...s.examB].map(blockOf));
  for (const blk of heldBlocks) {
    const snippet = B.decode(tokens.subarray(blk * BLOCK + 200, blk * BLOCK + 260));
    if (snippet.length === 60) assert.ok(!lesson.includes(snippet), `lesson leaks held-out block ${blk}`);
  }
});

test('a warm-up lesson counts only while it is the current lesson', () => {
  const stages = [{ warmup: true }, { warmup: false }, { warmup: false }];
  assert.deepEqual(scoredStages(stages, 0), [0]);
  assert.deepEqual(scoredStages(stages, 2), [1, 2]);
});

test('a lesson too short for two exams is refused', () => {
  assert.throws(() => splitStage('short', B.encode('tiny text '.repeat(100)), { key: KEY, holdout: 0.15, count: 10 }));
});
