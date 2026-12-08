// Augmentation helpers for learning from one ARC task: the 8 rotations and reflections, and
// colour relabellings. Every augmentation must be exactly undoable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { D4, permuteColours, randomPerm, invertPerm, augmentPair } from '../world/arc-augment.js';

const g = [[1, 2, 3], [4, 5, 6]];

test('D4 has 8 distinct transforms, each undone by its inverse', () => {
  assert.equal(D4.length, 8);
  const seen = new Set();
  for (const [fwd, back] of D4) {
    const t = fwd(g);
    assert.deepEqual(back(t), g);
    seen.add(JSON.stringify(t));
  }
  assert.equal(seen.size, 8);
  assert.deepEqual(D4[0][0](g), g, 'the first transform is the identity');
});

test('transforms never mutate their input', () => {
  const before = JSON.stringify(g);
  for (const [fwd, back] of D4) back(fwd(g));
  assert.equal(JSON.stringify(g), before);
});

test('colour permutations relabel every cell and are undone by their inverse', () => {
  const perm = [0, 2, 1, 3, 4, 5, 6, 7, 8, 9];
  assert.deepEqual(permuteColours([[1, 2], [0, 1]], perm), [[2, 1], [0, 2]]);
  const r = rng(5);
  for (let i = 0; i < 50; i++) {
    const p = randomPerm(r, true);
    assert.equal(p.length, 10);
    assert.deepEqual([...p].sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 'a permutation of 0..9');
    assert.equal(p[0], 0, 'keepZero keeps the background colour 0 in place');
    assert.deepEqual(permuteColours(permuteColours(g, p), invertPerm(p)), g);
  }
  const free = randomPerm(rng(9), false);
  assert.deepEqual([...free].sort((a, b) => a - b), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
});

test('augmentPair applies the same transform and relabelling to input and output', () => {
  const pair = { input: [[1, 0], [0, 2]], output: [[2, 0], [0, 1]] };
  const perm = [0, 3, 4, 1, 2, 5, 6, 7, 8, 9];
  const a = augmentPair(pair, 1, perm);
  assert.deepEqual(a.input, permuteColours(D4[1][0](pair.input), perm));
  assert.deepEqual(a.output, permuteColours(D4[1][0](pair.output), perm));
});
