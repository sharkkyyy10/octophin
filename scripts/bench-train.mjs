// A repeatable training workload for speed work: dense and sparse training steps on task text.
// It prints only a checksum of the trained weights, so a faster version must print the same line;
// set BENCH_TIME=1 to also print the time per step.
//   node scripts/bench-train.mjs
import * as B from '../brain/brain.js';
import { SparseTrainer } from '../brain/sparse.js';

const txt = B.encode('force 3 4=$1*$2\nmass H2(CO2)3=1*$1+12*$3+16*$2*$3\nvelocity 1 2 3=$1+$2*$3\n'.repeat(10));
const pos = Array.from({ length: 32 }, (_, i) => 133 + i * 7);
const d = B.createBrain({ ...B.DEFAULT_CFG, n: 128, H: 256, A: 2 }, 1), td = new B.Trainer(d, { lr: 1e-3 });
const s = B.createBrain({ ...B.DEFAULT_CFG, n: 128, H: 512, A: 8 }, 1), ts = new SparseTrainer(s, { lr: 1e-3, k: 2, lazy: true });
let t = performance.now();
for (let i = 0; i < 15; i++) td.step(pos.map(() => txt), pos);
const dense = (performance.now() - t) / 15;
t = performance.now();
for (let i = 0; i < 8; i++) ts.step(pos.map(() => txt), pos);
const sparse = (performance.now() - t) / 8;
let sum = 0;
for (const p of [d.params, s.params]) for (let i = 0; i < p.length; i += 97) sum += p[i] * ((i % 13) + 1);
console.log(`weights checksum ${sum.toFixed(4)}`);
if (process.env.BENCH_TIME) console.log(`dense ${dense.toFixed(1)} ms/step, sparse ${sparse.toFixed(1)} ms/step`);
