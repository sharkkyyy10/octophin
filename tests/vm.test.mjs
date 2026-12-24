// The genome machine: exact gradients through every instruction (loops and fast memory included),
// the glass (bounds, gas, no way out of its own arrays), and learning.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { rng } from '../brain/brain.js';
import { OPS, GAS, MAX_PROG, normalise, layout, schedule, createGenomeBrain, GenomeTrainer, evaluateGenome, scoreAt, seedGenome, encode } from '../brain/vm.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const text = encode('Alice was beginning to get very tired of sitting by her sister on the bank. '.repeat(40));

test('gradients are exact through every register instruction and a loop', () => {
  // Gradients flow through fast-memory reads but not back through earlier writes (truncated, as
  // in fast-weight models without backprop through time), so the exact check runs without writes;
  // the memory's effect is tested below.
  const g = normalise({ D: 6, K: 3, S: 7, blocks: 3, prog: [[1, 3, 0, 0, 0], [6, 4, 3, 0, 0], [7, 0, 2, 1, 0], [2, 5, 3, 4, 0], [4, 5, 5, 0, 0], [3, 6, 5, 1, 0], [5, 6, 6, 0, 0], [1, 6, 6, 0, 1]] });
  for (const op of [1, 2, 3, 4, 5, 6, 7]) assert.ok(g.prog.some((x) => x[0] === op), `op ${op} not exercised`);
  const b = createGenomeBrain(g, 3);
  const starts = [10, 30];
  const tr = new GenomeTrainer(b, { lr: 0, clip: 1e9 });
  tr.step(text, starts, 4);
  const G = Float32Array.from(tr.G);
  const loss = () => new GenomeTrainer(b, { lr: 0, clip: 1e9 }).step(text, starts, 4);
  const r = rng(5);
  let worst = 0, checked = 0;
  for (let k = 0; k < 300; k++) {
    const i = Math.floor(r() * b.params.length), o = b.params[i];
    b.params[i] = o + 1e-3; const up = loss();
    b.params[i] = o - 1e-3; const dn = loss();
    b.params[i] = o;
    const num = (up - dn) / 2e-3;
    if (Math.abs(num) + Math.abs(G[i]) < 1e-5) continue;
    checked++;
    worst = Math.max(worst, Math.abs(num - G[i]) / (Math.abs(num) + Math.abs(G[i])));
  }
  assert.ok(checked >= 8, `only ${checked} parameters had gradient`);
  assert.ok(worst < 1e-2, `worst relative gradient error ${worst}`); // the brain's gradient tests use the same tolerance (float32)
});

test('the glass: any junk becomes a bounded genome, and every run is gas-limited', () => {
  const junk = normalise({ D: 1e9, K: -3, S: 99, blocks: 1e6, prog: Array.from({ length: 500 }, (_, i) => [i * 7919, -i, 1e9, NaN, i]) });
  assert.ok(junk.D <= 128 && junk.K >= 1 && junk.S <= 16 && junk.blocks <= 32);
  assert.equal(junk.prog.length, MAX_PROG);
  for (const [op, dst, a, b, w] of junk.prog) {
    assert.ok(op >= 1 && op <= 9 && dst >= junk.K && dst < junk.S && a < junk.S && b < junk.S && w < junk.blocks);
  }
  const runaway = Array.from({ length: 64 }, (_, i) => (i % 2 ? [OPS.ADD, 1, 1, 1, 0] : [OPS.LOOP, 0, 63, 3, 0]));
  // loop headers cost gas too, so the run is cut off by gas with fewer than GAS emitted steps
  const cut = schedule(runaway).length;
  assert.ok(cut <= GAS && cut > GAS / 4, `runaway program cut at ${cut}`);
  const b = createGenomeBrain(junk, 1);
  assert.equal(b.params.length, layout(junk).size);
  assert.ok(Number.isFinite(evaluateGenome(b, text, [5])));
});

test('the machine has no way out of its own arrays', () => {
  const src = fs.readFileSync(path.join(ROOT, 'brain/vm.js'), 'utf8').replace(/\/\/[^\n]*/g, '');
  const escapes = [/\beval\s*\(/, /\bFunction\s*\(/, /\bfetch\s*\(/, /\bimport\s*\(/, /\brequire\s*\(/, /\bprocess\b/, /\bglobalThis\b/, /\bdocument\b/, /\bwindow\b/, /\bXMLHttpRequest\b/, /\bWebSocket\b/, /\bsetTimeout\b/];
  for (const re of escapes) assert.ok(!re.test(src), `vm.js must not use ${re}`);
  const imports = [...src.matchAll(/^import .* from '([^']+)';$/gm)].map((m) => m[1]);
  assert.deepEqual(imports, ['./brain.js'], 'vm.js may import only the brain helpers');
});

test('a genome learns, and the fast memory is written and read during a window', () => {
  const s = createGenomeBrain(seedGenome(16), 1);
  const tr = new GenomeTrainer(s, { lr: 3e-3 });
  const ev = [5, 100, 200, 400, 800];
  const before = evaluateGenome(s, text, ev);
  const r = rng(9);
  for (let i = 0; i < 100; i++) tr.step(text, Array.from({ length: 8 }, () => Math.floor(r() * (text.length - 10))));
  assert.ok(evaluateGenome(s, text, ev) < before - 1, 'the seed genome did not learn');
  // a genome whose output depends only on the fast memory: it must change across a window
  const g = normalise({ D: 8, K: 2, S: 5, blocks: 1, prog: [[OPS.FASTWRITE, 2, 0, 1, 0], [OPS.FASTREAD, 4, 0, 0, 0]] });
  const m = createGenomeBrain(g, 2);
  assert.notEqual(evaluateGenome(m, text, [10], 1), evaluateGenome(m, text, [10], 8), 'memory had no effect within a window');
});

test('normalising is idempotent: a valid genome comes back unchanged', () => {
  const r = rng(11);
  for (let i = 0; i < 300; i++) {
    const g = normalise({ D: 8 + Math.floor(r() * 40), K: 1 + Math.floor(r() * 7), S: 2 + Math.floor(r() * 15), blocks: 1 + Math.floor(r() * 9), prog: Array.from({ length: 1 + Math.floor(r() * 20) }, () => Array.from({ length: 5 }, () => Math.floor(r() * 50))) });
    assert.deepEqual(normalise(g), g);
  }
});

test('greedy decoding reads the prompt, stops at the stop token and is deterministic', async () => {
  const { decodeGreedy } = await import('../brain/vm.js');
  const s = createGenomeBrain(seedGenome(16), 4);
  const tr = new GenomeTrainer(s, { lr: 5e-3 });
  const t = encode('ab=ba\n'.repeat(60));
  const r = rng(2);
  for (let i = 0; i < 150; i++) tr.step(t, Array.from({ length: 8 }, () => 6 * Math.floor(r() * 50)), 6);
  const out = decodeGreedy(s, encode('\nab='), 8, 0);
  assert.deepEqual(out, decodeGreedy(s, encode('\nab='), 8, 0));
  assert.ok(out.length <= 8);
  assert.equal(String.fromCharCode(...out.map((c) => c + 31)), 'ba', 'a memorised answer should come back');
});

test('weight inheritance copies everything the child shares with its parent', async () => {
  const { inheritParams } = await import('../brain/vm.js');
  const parent = createGenomeBrain(seedGenome(8), 3);
  const same = inheritParams(parent.genome, parent, 9);
  assert.deepEqual(same.params, parent.params, 'an unchanged genome inherits every weight');
  const bigger = normalise({ ...parent.genome, blocks: parent.genome.blocks + 2 });
  const child = inheritParams(bigger, parent, 9);
  const Lp = layout(parent.genome), Lc = layout(child.genome), D = 8;
  assert.deepEqual(child.params.subarray(Lc.E, Lc.Wb), parent.params.subarray(Lp.E, Lp.Wb));
  assert.deepEqual(child.params.subarray(Lc.Wb, Lc.Wb + parent.genome.blocks * D * D), parent.params.subarray(Lp.Wb, Lp.Bb));
  assert.deepEqual(child.params.subarray(Lc.Wout, Lc.size), parent.params.subarray(Lp.Wout, Lp.size));
  const fresh = child.params.subarray(Lc.Wb + parent.genome.blocks * D * D, Lc.Bb);
  assert.ok(fresh.some((v) => v !== 0), 'new blocks keep their fresh initialisation');
  assert.equal(inheritParams(normalise({ ...parent.genome, D: 16 }), parent, 1).genome.D, 16, 'a different width starts fresh');
});

test('nested empty loops cannot run past the gas limit', async () => {
  const { schedule, GAS, OPS } = await import('../brain/vm.js');
  // 15 nested loops, each with 4 repetitions and a body that is just the next loop
  const prog = [];
  for (let i = 0; i < 15; i++) prog.push([OPS.LOOP, 0, 15 - i, 3, 0]);
  const t0 = Date.now();
  const out = schedule(prog, GAS, 32);
  assert.ok(Date.now() - t0 < 1000, 'the schedule must stop quickly');
  assert.ok(out.length <= GAS);
});

test('heavy instructions cost more gas when the width grows', async () => {
  const { schedule, OPS } = await import('../brain/vm.js');
  const prog = [[OPS.LOOP, 0, 1, 3, 0], [OPS.FASTREAD, 1, 1, 0, 0]];
  const narrow = schedule(Array.from({ length: 16 }, () => prog).flat(), 4000, 32).length;
  const wide = schedule(Array.from({ length: 16 }, () => prog).flat(), 4000, 128).length;
  assert.ok(wide <= narrow, 'a wider genome gets no more heavy steps than a narrow one');
});

test('junk instructions and junk tokens are made safe', async () => {
  const g = normalise({ D: 8, K: 2, S: 4, blocks: 1, prog: [[1], 'x', null, [2, 1, 1, 1, 1, 9]] });
  for (const ins of g.prog) { assert.equal(ins.length, 5); assert.ok(ins.every(Number.isInteger)); }
  const b = createGenomeBrain(g, 1);
  const s = scoreAt(b, Uint8Array.from([500, 2, 3, 4, 200, 1]), [2], 3);
  assert.ok(Number.isFinite(s), 'out-of-range tokens must not produce NaN');
});
