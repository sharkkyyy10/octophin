// The genome species, living beside the creature. Each night, after sleep, this continues the
// MAP-Elites evolution of genomes (brain/vm.js programs) on the current lesson for a fixed time.
// Evolution is steered only by a validation slice of TRAINING blocks; the best genome's exam-B
// score is computed for the public record, never used to choose. The archive (genomes and their
// scores, no weights) travels between nights as a release asset; a paused creature pauses it too.
//
//   node ci/genome-cycle.mjs --seconds 600
import fs from 'node:fs';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { createGenomeBrain, GenomeTrainer, evaluateGenome, scoreAt, seedGenome, normalise, schedule } from '../brain/vm.js';
import { mutate, crossover, Archive, cellOf } from '../brain/genome-evolve.js';
import { args, loadStages, loadCreature, loadLineage, saveLineage, WORK, log } from './common.mjs';

const a = args();
const seconds = Number(a.seconds || 60);
const candidateSeconds = Number(a.candidate || Math.max(1, Math.min(20, seconds / 20)));
const FILE = path.join(WORK, 'genome-archive.json');

const creature = loadCreature();
if (!creature) { log('no creature yet; the genome species waits'); process.exit(0); }
if (creature.meta.paused) { log('the creature is paused; the genome species waits too'); process.exit(0); }
const stages = loadStages();
const stage = Math.min(creature.meta.stage, stages.length - 1);
const st = stages[stage];
if (st.warmup) { log('warm-up lesson: the genome species starts with the first book'); process.exit(0); }

const archive = new Archive();
let generation = 0;
if (fs.existsSync(FILE)) {
  try {
    const saved = JSON.parse(fs.readFileSync(FILE, 'utf8'));
    generation = Number.isInteger(saved.generation) ? saved.generation : 0;
    // scores from another lesson are not comparable: keep the genomes, re-judge them below
    for (const e of (saved.elites || []).slice(0, 64)) if (e && e.genome) archive.offer(normalise(e.genome), saved.stage === stage ? Number(e.fitness) || 99 : 99);
  } catch { log('unreadable archive; starting afresh'); }
}
if (archive.elites().length === 0) archive.offer(seedGenome(32), 99);

const rand = B.rng(creature.meta.gen * 977 + generation * 31 + 5);
const valBlocks = st.train.filter((_, i) => i % 10 === 0), fitBlocks = st.train.filter((_, i) => i % 10 !== 0);
const starts = (blocks, n) => {
  const out = [];
  for (let i = 0; i < n * 3 && out.length < n; i++) { const [s, e] = blocks[Math.floor(rand() * blocks.length)]; if (e - s > 40) out.push(s + 16 + Math.floor(rand() * (e - s - 40))); }
  return out;
};
const valStarts = starts(valBlocks, 80);
const train = (genome, secs, seed) => {
  const brain = createGenomeBrain(genome, seed), tr = new GenomeTrainer(brain, { lr: 3e-3 });
  const t0 = Date.now();
  while ((Date.now() - t0) / 1000 < secs) tr.step(st.tokens, starts(fitBlocks, 8), 8);
  return brain;
};

const t0 = Date.now();
let tried = 0;
while ((Date.now() - t0) / 1000 < seconds - candidateSeconds * 3) {
  const p1 = archive.sample(rand), p2 = archive.sample(rand);
  const g = tried === 0 && p1.fitness === 99 ? p1.genome : p2 && rand() < 0.3 ? crossover(p1.genome, p2.genome, rand) : mutate(p1.genome, rand);
  const fit = +evaluateGenome(train(g, candidateSeconds, tried + 1), st.tokens, valStarts, 8).toFixed(4);
  if (Number.isFinite(fit)) archive.offer(g, fit);
  tried++;
}
generation++;
const best = archive.best();
const champion = train(best.genome, candidateSeconds * 3, 7);
const examB = +scoreAt(champion, st.tokens, st.examB.slice(0, 600), 8).toFixed(4);
fs.mkdirSync(WORK, { recursive: true });
fs.writeFileSync(FILE, JSON.stringify({ generation, stage, lesson: st.name, time: new Date().toISOString(), elites: archive.elites().map((e) => ({ genome: e.genome, fitness: e.fitness })) }));
const lineage = loadLineage();
lineage.events.push({
  gen: creature.meta.gen, time: new Date().toISOString(), event: 'genome', stage, stageName: st.name,
  genomeGeneration: generation, candidates: tried, cells: archive.elites().length,
  validation: best.fitness, examB, instructions: best.genome.prog.length, depth: schedule(best.genome.prog).length, cell: cellOf(best.genome),
});
saveLineage(lineage);
log(`genome species generation ${generation}: ${tried} candidates, ${archive.elites().length} cells, best validation ${best.fitness}, exam B ${examB} bits/char`);
