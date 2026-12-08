// Phase 3: the learning-progress chooser, including checks that it cannot be gamed into
// neglecting lessons.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { progress, chooseLesson } from '../ci/curiosity.mjs';

test('progress is the mean absolute change over the last k probes', () => {
  assert.equal(progress([3]), Infinity);
  assert.ok(Math.abs(progress([5, 4, 3, 2.5], 3) - 2.5 / 3) < 1e-12);
  assert.ok(Math.abs(progress([9, 9, 5, 4, 3, 2.5], 3) - 2.5 / 3) < 1e-12, 'only the last k probes count');
  assert.ok(progress([2, 2.6], 3) > 0, 'forgetting counts as movement');
});

test('unmeasured lessons are visited first, then the fastest mover wins', () => {
  assert.equal(chooseLesson([[3, 2.9], [4]], { epsilon: 0 }), 1);
  assert.equal(chooseLesson([[3, 2.9, 2.8], [4, 3, 2]], { epsilon: 0 }), 1);
  assert.equal(chooseLesson([[3, 2.0], [4, 3.9]], { epsilon: 0 }), 0);
});

test('epsilon keeps every lesson in play: a stalled lesson is still picked about epsilon / n of the time', () => {
  const h = [[3, 2], [3, 3], [3, 3], [3, 3]];
  const counts = [0, 0, 0, 0], r = rng(3);
  for (let i = 0; i < 20_000; i++) counts[chooseLesson(h, { epsilon: 0.1, rand: r })]++;
  for (let i = 1; i < 4; i++) assert.ok(counts[i] / 20_000 > 0.018 && counts[i] / 20_000 < 0.032, `lesson ${i}: ${counts[i]}`);
});

test('noise cannot capture the curriculum forever: a jittering lesson loses to a real improver', () => {
  const jitter = [3, 3.01, 2.99, 3.01, 2.99];
  const real = [4, 3.6, 3.2, 2.8, 2.4];
  assert.equal(chooseLesson([jitter, real], { epsilon: 0 }), 1);
});

test('the chooser refuses an empty curriculum and stays in range', () => {
  assert.throws(() => chooseLesson([]));
  assert.equal(chooseLesson([[1, 1]], { epsilon: 1, rand: () => 0.999999 }), 0);
});
