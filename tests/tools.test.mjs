// Release pruning and curriculum text cleaning.
import test from 'node:test';
import assert from 'node:assert/strict';
import { choosePrune, genOf } from '../ci/prune-releases.mjs';
import { strip, normalise, mirrorPaths } from '../ci/fetch-texts.mjs';

test('pruning keeps the newest releases and every 10th generation forever', () => {
  const tags = [];
  for (let g = 1; g <= 200; g++) { tags.push(`gen-${g}`); if (g % 4 === 0) tags.push(`gen-${g}-night-${g / 4}`); }
  tags.push('v1.0.0');
  const doomed = new Set(choosePrune(tags, 60));
  assert.ok(!doomed.has('gen-200') && !doomed.has('gen-200-night-50'));
  assert.ok(!doomed.has('gen-10') && !doomed.has('gen-100'));
  assert.ok(doomed.has('gen-11') && doomed.has('gen-12-night-3'));
  assert.ok(!doomed.has('v1.0.0'), 'non-generation tags are never touched');
  assert.equal(tags.length - doomed.size, 60 + 15 + 1);
  assert.deepEqual(genOf('gen-7-night-2'), { gen: 7, night: 2 });
});

test('Gutenberg header and footer are stripped and typography becomes ASCII', () => {
  const raw = 'junk\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n“Hello,” she said — it’s fine…\n\n\n\nEnd.\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence';
  assert.equal(strip(raw), '"Hello," she said -- it\'s fine...\n\nEnd.\n');
  assert.equal(normalise('a béc'), 'a b c\n');
});

test('mirror paths follow the Gutenberg directory scheme', () => {
  assert.deepEqual(mirrorPaths(11).slice(1), ['/1/11/11-0.txt', '/1/11/11.txt']);
  assert.equal(mirrorPaths(1342)[1], '/1/3/4/1342/1342-0.txt');
  assert.equal(mirrorPaths(100)[1], '/1/0/100/100-0.txt');
  assert.equal(mirrorPaths(7)[1], '/0/7/7-0.txt');
});
