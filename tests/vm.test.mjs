// The genome machine: exact gradients through every instruction (loops and fast memory included),
// the glass (bounds, gas, no way out of its own arrays), and learning.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { rng } from '../brain/brain.js';
import { OPS, GAS, MAX_PROG, normalise, layout, schedule, createGenomeBrain, GenomeTrainer, evaluateGenome, seedGenome, encode } from '../brain/vm.js';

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
  assert.equal(schedule(runaway).length, GAS);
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
