import test from 'node:test';
import assert from 'node:assert/strict';
import { PRIMS, NAMES, apply } from '../world/arc.js';

const NEW_NAMES = [
  'removeSingles',
  'keepLargestColour',
  'fillEnclosed',
  'outline',
  'dedupeRows',
  'dedupeCols',
  'mirrorRight',
  'mirrorDown',
  'splitAnd',
  'splitOr',
  'splitXor',
  'mostCommonObject',
  'gravityObjects',
  'colourCount',
];

const clone = (g) => g.map((r) => [...r]);

test('NAMES includes all new object-level primitives', () => {
  for (const name of NEW_NAMES) {
    assert.ok(NAMES.includes(name), `missing ${name} in NAMES`);
    assert.equal(typeof PRIMS[name], 'function', `${name} must be a function in PRIMS`);
  }
});

test('removeSingles clears 1-cell objects while keeping larger objects', () => {
  const g = [
    [0, 1, 0, 2],
    [0, 1, 0, 0],
    [3, 0, 4, 4],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.removeSingles(g), [
    [0, 1, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 4, 4],
  ]);
  assert.deepEqual(g, snap);
});

test('keepLargestColour keeps only the most frequent non-background colour', () => {
  const g = [
    [0, 2, 0],
    [3, 2, 2],
    [0, 3, 0],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.keepLargestColour(g), [
    [0, 2, 0],
    [0, 2, 2],
    [0, 0, 0],
  ]);
  assert.deepEqual(g, snap);
  assert.equal(PRIMS.keepLargestColour([[0, 0], [0, 0]]), null);
});

test('fillEnclosed colours interior background pockets 8 and leaves border-connected pockets unchanged', () => {
  const g = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.fillEnclosed(g), [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 8, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0],
  ]);
  assert.deepEqual(g, snap);
});

test('outline sets background cells 4-adjacent to non-background cells to 8', () => {
  const g = [
    [0, 0, 0, 0],
    [0, 2, 0, 0],
    [0, 0, 0, 0],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.outline(g), [
    [0, 8, 0, 0],
    [8, 2, 8, 0],
    [0, 8, 0, 0],
  ]);
  assert.deepEqual(g, snap);
});

test('dedupeRows and dedupeCols drop consecutive duplicate lines', () => {
  const g = [
    [1, 1, 2, 2],
    [1, 1, 2, 2],
    [3, 3, 4, 4],
    [1, 1, 2, 2],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.dedupeRows(g), [
    [1, 1, 2, 2],
    [3, 3, 4, 4],
    [1, 1, 2, 2],
  ]);
  assert.deepEqual(PRIMS.dedupeCols(g), [
    [1, 2],
    [1, 2],
    [3, 4],
    [1, 2],
  ]);
  assert.deepEqual(g, snap);
});

test('mirrorRight and mirrorDown append mirrored copies and respect 30x30 limit', () => {
  const g = [
    [1, 2],
    [3, 4],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.mirrorRight(g), [
    [1, 2, 2, 1],
    [3, 4, 4, 3],
  ]);
  assert.deepEqual(PRIMS.mirrorDown(g), [
    [1, 2],
    [3, 4],
    [3, 4],
    [1, 2],
  ]);
  assert.deepEqual(g, snap);

  const wide = [Array(16).fill(1)];
  const tall = Array.from({ length: 16 }, () => [1]);
  assert.equal(apply(['mirrorRight'], wide), null);
  assert.equal(apply(['mirrorDown'], tall), null);
});

test('splitAnd, splitOr, splitXor overlay halves across a horizontal or vertical separator', () => {
  const horiz = [
    [1, 0, 2],
    [0, 0, 1],
    [5, 5, 5],
    [3, 0, 0],
    [0, 4, 0],
  ];
  const hSnap = clone(horiz);
  assert.deepEqual(PRIMS.splitAnd(horiz), [
    [8, 0, 0],
    [0, 0, 0],
  ]);
  assert.deepEqual(PRIMS.splitOr(horiz), [
    [8, 0, 8],
    [0, 8, 8],
  ]);
  assert.deepEqual(PRIMS.splitXor(horiz), [
    [0, 0, 8],
    [0, 8, 8],
  ]);
  assert.deepEqual(horiz, hSnap);

  const vert = [
    [1, 0, 4, 0, 2],
    [0, 3, 4, 0, 5],
  ];
  const vSnap = clone(vert);
  assert.deepEqual(PRIMS.splitAnd(vert), [
    [0, 0],
    [0, 8],
  ]);
  assert.deepEqual(PRIMS.splitOr(vert), [
    [8, 8],
    [0, 8],
  ]);
  assert.deepEqual(PRIMS.splitXor(vert), [
    [8, 8],
    [0, 0],
  ]);
  assert.deepEqual(vert, vSnap);

  assert.equal(PRIMS.splitAnd([[1, 2], [3, 4]]), null);
  assert.equal(PRIMS.splitOr([[0, 0, 0], [1, 1, 0], [0, 0, 0]]), null);
});

test('mostCommonObject crops to the most frequent object shape and breaks ties row-major', () => {
  const g = [
    [0, 1, 1, 0, 2],
    [0, 0, 0, 0, 2],
    [3, 3, 0, 2, 0],
    [0, 0, 0, 2, 0],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.mostCommonObject(g), [
    [2],
    [2],
  ]);
  assert.deepEqual(g, snap);

  const tie = [
    [0, 1, 0, 2],
    [0, 0, 0, 2],
  ];
  assert.deepEqual(PRIMS.mostCommonObject(tie), [[1]]);
  assert.equal(PRIMS.mostCommonObject([[0, 0], [0, 0]]), null);
});

test('gravityObjects drops each object rigidly from lowest to highest', () => {
  const g = [
    [1, 1, 0],
    [1, 0, 0],
    [0, 0, 0],
    [0, 2, 0],
    [0, 0, 3],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.gravityObjects(g), [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [1, 1, 0],
    [1, 2, 3],
  ]);
  assert.deepEqual(g, snap);

  const stacked = [
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 0],
    [0, 2, 0],
    [0, 0, 0],
  ];
  assert.deepEqual(PRIMS.gravityObjects(stacked), [
    [0, 0, 0],
    [0, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 2, 0],
  ]);
});

test('colourCount returns distinct non-background colours in row-major order', () => {
  const g = [
    [0, 4, 0, 2],
    [3, 4, 0, 1],
  ];
  const snap = clone(g);
  assert.deepEqual(PRIMS.colourCount(g), [[4, 2, 3, 1]]);
  assert.deepEqual(g, snap);
  assert.equal(PRIMS.colourCount([[0, 0], [0, 0]]), null);
});

test('no primitive mutates its input grid', () => {
  const sample = [
    [0, 1, 0, 2, 0],
    [0, 1, 0, 0, 0],
    [3, 3, 3, 3, 3],
    [0, 4, 0, 4, 0],
    [0, 0, 0, 0, 0],
  ];
  for (const name of NEW_NAMES) {
    const snap = clone(sample);
    PRIMS[name](sample);
    assert.deepEqual(sample, snap, `${name} mutated input`);
  }
});
