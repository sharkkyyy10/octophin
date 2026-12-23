// Structural evolution of genomes: mutations and crossover always yield valid genomes, and the
// MAP-Elites archive keeps the best genome of each kind (length x loops x fast memory).
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { OPS, MAX_PROG, normalise, seedGenome, schedule } from '../brain/vm.js';
import { mutate, crossover, cellOf, Archive, MUTATIONS } from '../brain/genome-evolve.js';

const valid = (g) => {
  const n = normalise(g);
  assert.deepEqual(n.prog, g.prog, 'a genome must already be normalised');
  assert.ok(g.prog.length >= 1 && g.prog.length <= MAX_PROG);
  assert.ok(schedule(g.prog).length >= 1);
};

test('every mutation keeps the genome valid, and mutation changes it', () => {
  const r = rng(1);
  let g = seedGenome(16);
  let changed = 0;
  for (let i = 0; i < 2000; i++) {
    const m = mutate(g, r);
    valid(m);
    if (JSON.stringify(m) !== JSON.stringify(g)) changed++;
    g = m;
  }
  assert.ok(changed > 1500, `mutation rarely changed anything (${changed})`);
  assert.ok(MUTATIONS.length >= 6);
});

test('mutations can grow loops, fast memory and new weight blocks', () => {
  const r = rng(2);
  let sawLoop = false, sawFast = false, grewBlocks = false;
  let g = seedGenome(16);
  for (let i = 0; i < 3000 && !(sawLoop && sawFast && grewBlocks); i++) {
    g = mutate(g, r);
    if (g.prog.some((x) => x[0] === OPS.LOOP)) sawLoop = true;
    if (g.prog.some((x) => x[0] === OPS.FASTREAD) && g.prog.some((x) => x[0] === OPS.FASTWRITE)) sawFast = true;
    if (g.blocks > 4) grewBlocks = true;
  }
  assert.ok(sawLoop && sawFast && grewBlocks, `loop ${sawLoop} fast ${sawFast} blocks ${grewBlocks}`);
});

test('crossover mixes two parents into a valid child', () => {
  const r = rng(3);
  let a = seedGenome(16), b = seedGenome(16);
  for (let i = 0; i < 30; i++) { a = mutate(a, r); b = mutate(b, r); }
  for (let i = 0; i < 200; i++) valid(crossover(a, b, r));
  assert.equal(crossover(a, b, r).D, 16);
});

test('the archive keeps the best genome per cell and lists elites', () => {
  const g = seedGenome(16);
  const key = cellOf(g);
  assert.equal(typeof key, 'string');
  const arch = new Archive();
  assert.equal(arch.offer(g, 3.0), true);
  assert.equal(arch.offer(g, 3.5), false, 'a worse genome in the same cell is refused');
  assert.equal(arch.offer(g, 2.5), true);
  assert.equal(arch.elites().length, 1);
  assert.equal(arch.elites()[0].fitness, 2.5);
  assert.equal(arch.best().fitness, 2.5);
  const loopy = normalise({ ...g, prog: [[OPS.LOOP, 4, 2, 1, 0], ...g.prog] });
  assert.notEqual(cellOf(loopy), key, 'loops put a genome in another cell');
  arch.offer(loopy, 4.0);
  assert.equal(arch.elites().length, 2);
  assert.equal(arch.best().fitness, 2.5);
  assert.ok(arch.sample(rng(4)));
});
