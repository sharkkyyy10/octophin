// Runs the roadmap experiments for the weekly workflow: every phase in its own process and its
// own output folder (so no two write the same file), at most `--parallel` at a time, then
// merges each phase's gate entry into one results/gates.json in `--out`.
//
//   node experiments/run.mjs --out results-out [--quick] [--parallel 4] [--phases 1,2,3]
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { ROOT, args } from './lib.mjs';

const a = args();
const out = path.resolve(a.out || 'results-out');
const phases = (a.phases || '1,2,3,4,5,6').split(',').map(Number).filter((n) => n >= 1 && n <= 6);
const parallel = Math.max(1, Number(a.parallel || 4));
const extra = a.quick === 'true' ? ['--quick'] : [];
fs.mkdirSync(out, { recursive: true });

function runPhase(n) {
  const dir = path.join(out, `phase${n}-work`);
  fs.mkdirSync(dir, { recursive: true });
  fs.copyFileSync(path.join(ROOT, 'results', 'gates.json'), path.join(dir, 'gates.json'));
  const log = fs.openSync(path.join(out, `phase${n}.log`), 'w');
  const lineage = n === 6 && fs.existsSync('work/lineage.json') ? ['--lineage', 'work/lineage.json'] : [];
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [path.join(ROOT, 'experiments', `phase${n}.mjs`), ...extra, ...lineage], {
      cwd: ROOT, env: { ...process.env, OCTOPHIN_RESULTS: dir }, stdio: ['ignore', log, log],
    });
    child.on('close', (code) => { fs.closeSync(log); console.log(`phase ${n}: exit ${code}`); resolve({ n, code, dir }); });
  });
}

const queue = [...phases], done = [];
await Promise.all(Array.from({ length: Math.min(parallel, queue.length) }, async () => {
  while (queue.length) done.push(await runPhase(queue.shift()));
}));

const gates = JSON.parse(fs.readFileSync(path.join(ROOT, 'results', 'gates.json'), 'utf8'));
for (const { n, code, dir } of done.sort((x, y) => x.n - y.n)) {
  if (code !== 0 || !fs.existsSync(path.join(dir, `phase${n}.json`))) continue;
  fs.copyFileSync(path.join(dir, `phase${n}.json`), path.join(out, `phase${n}.json`));
  const mine = JSON.parse(fs.readFileSync(path.join(dir, 'gates.json'), 'utf8')).gates.find((g) => g.phase === n);
  const i = gates.gates.findIndex((g) => g.phase === n);
  if (mine && i >= 0) gates.gates[i] = mine;
}
gates.updated = new Date().toISOString();
fs.writeFileSync(path.join(out, 'gates.json'), `${JSON.stringify(gates, null, 1)}\n`);
const failed = done.filter((d) => d.code !== 0).map((d) => d.n);
console.log(`experiments finished${failed.length ? `; phases that crashed: ${failed.join(', ')}` : ''}`);
process.exit(failed.length ? 1 : 0);
