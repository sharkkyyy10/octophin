// Length generalisation: can a creature solve longer problems than it practised? Genomes evolve on
// self-play tasks at short lengths (fitness: exact answers on validation tasks of those lengths);
// the genome machine sees only 4 characters directly, so to read a whole question it must evolve
// its own way of carrying it (fast memory, loops). The hand-written brain gets a 32-character
// window that sees whole questions. Both train for the same time on the same short tasks and are
// scored on a sealed test whose lengths go beyond practice.
//
//   node experiments/genome-reason.mjs --quick
import * as B from '../brain/brain.js';
import { createGenomeBrain, GenomeTrainer, decodeGreedy, seedGenome, schedule, normalise, inheritParams, OPS } from '../brain/vm.js';
import { mutate, crossover, Archive, cellOf } from '../brain/genome-evolve.js';
import { makeTask, line } from '../world/selfplay.js';
import { answer } from './selfplay.mjs';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
// --k sets how many characters the genome sees directly (the machine allows up to 8)
// --inherit: children start from their parent's trained weights (weight inheritance)
const P = { candidates: quick ? 40 : 300, candidateSeconds: quick ? 6 : 20, finalSeconds: quick ? 180 : 1200, D: 32, win: 24, K: Number(a.k || 4), inherit: a.inherit === 'true' };
const TRAIN = { count: 8, sort: 6, reverse: 6, add: 3 }; // longest practised length per family
const SEALED = { count: [4, 8, 12, 16], sort: [3, 6, 9], reverse: [3, 6, 9], add: [2, 3, 4, 5] };
const FAM = Object.keys(TRAIN);
const rand = B.rng(17);
const task = (r) => { const f = FAM[Math.floor(r() * FAM.length)]; return makeTask(f, 1 + Math.floor(r() * TRAIN[f]), r); };

function corpus(r, n = 200) {
  const lines = Array.from({ length: n }, () => line(task(r)));
  const text = `\n${lines.join('')}`;
  const starts = [];
  for (let i = 0; i < text.length - 1; i++) if (text[i] === '\n') starts.push(i);
  return { tokens: B.encode(text), starts };
}

const solveG = (brain, t) => String.fromCharCode(...decodeGreedy(brain, B.encode(`\n${t.q}`), 24, 0).map((c) => c + 31)) === t.a;
const solveH = (brain, t) => answer(brain, t.q, 24) === t.a;

function trainGenome(genome, seconds, seed, parentBrain = null) {
  const brain = parentBrain ? inheritParams(genome, parentBrain, seed) : createGenomeBrain(genome, seed), tr = new GenomeTrainer(brain, { lr: 3e-3 });
  const r = B.rng(seed * 13 + 1);
  let c = corpus(r);
  const t0 = Date.now();
  let k = 0;
  while ((Date.now() - t0) / 1000 < seconds) {
    if (++k % 50 === 0) c = corpus(r);
    tr.step(c.tokens, Array.from({ length: 8 }, () => c.starts[Math.floor(r() * c.starts.length)]), P.win);
  }
  return brain;
}

const valTasks = Array.from({ length: 60 }, () => task(B.rng(555)));
{ const r = B.rng(555); for (let i = 0; i < valTasks.length; i++) valTasks[i] = task(r); }
const accuracy = (solve, brain, tasks) => tasks.filter((t) => solve(brain, t)).length / tasks.length;

const archive = new Archive();
const t0 = Date.now();
for (let c = 0; c < P.candidates; c++) {
  let g;
  if (c === 0) g = normalise({ ...seedGenome(P.D), K: P.K, S: Math.max(8, P.K + 4) });
  let parent = null;
  if (c > 0) { const p1 = archive.sample(rand), p2 = archive.sample(rand); parent = p1; g = p2 && rand() < 0.3 ? crossover(p1.genome, p2.genome, rand) : mutate(p1.genome, rand); }
  const trained = trainGenome(g, P.candidateSeconds, c + 1, P.inherit && parent ? parent.brain : null);
  const acc = accuracy(solveG, trained, valTasks);
  archive.offer(g, round(1 - acc, 4), { accuracy: acc, brain: P.inherit ? trained : undefined });
  if ((c + 1) % 10 === 0) console.log(`candidate ${c + 1}: best validation accuracy ${round(1 - archive.best().fitness, 3)} across ${archive.elites().length} cells`);
}

function sealed(solve, brain) {
  const r = B.rng(999), out = {};
  let inRange = 0, inN = 0, beyond = 0, beyondN = 0;
  for (const f of FAM) {
    out[f] = {};
    for (const len of SEALED[f]) {
      let ok = 0;
      for (let k = 0; k < 10; k++) if (solve(brain, makeTask(f, len, r))) ok++;
      out[f][len] = ok / 10;
      if (len <= TRAIN[f]) { inRange += ok; inN += 10; } else { beyond += ok; beyondN += 10; }
    }
  }
  return { byTask: out, practisedLengths: round(inRange / inN, 3), longerLengths: round(beyond / beyondN, 3) };
}

const best = archive.best();
console.log(`training the best genome and the hand-written brain for ${P.finalSeconds} s each`);
const gBrain = trainGenome(best.genome, P.finalSeconds, 99, P.inherit ? best.brain : null);
const hand = B.createBrain({ ...B.DEFAULT_CFG, n: 32, A: 3 }, 99);
{
  const tr = new B.Trainer(hand, { lr: 3e-3 }), r = B.rng(99);
  const t1 = Date.now();
  let c = corpus(r), k = 0, targets = [];
  const refresh = () => { targets = []; const txt = B.decode(c.tokens); let inA = false; for (let i = 32; i < txt.length; i++) { if (txt[i - 1] === '=') inA = true; if (inA) targets.push(i); if (txt[i] === '\n') inA = false; } };
  c = { ...c, tokens: B.encode(`${' '.repeat(32)}${B.decode(c.tokens)}`) }; refresh();
  while ((Date.now() - t1) / 1000 < P.finalSeconds) {
    if (++k % 50 === 0) { c = corpus(r); c = { ...c, tokens: B.encode(`${' '.repeat(32)}${B.decode(c.tokens)}`) }; refresh(); }
    const pos = Array.from({ length: 32 }, () => targets[Math.floor(r() * targets.length)]);
    tr.step(pos.map(() => c.tokens), pos);
  }
}
const opName = Object.fromEntries(Object.entries(OPS).map(([k, v]) => [v, k]));
const genomeScore = sealed(solveG, gBrain), handScore = sealed(solveH, hand);
const result = {
  name: 'Length generalisation (genomes on self-play tasks)', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(),
  settings: P, practisedUpTo: TRAIN, sealedTest: SEALED, seconds: Math.round((Date.now() - t0) / 1000),
  best: { cell: cellOf(best.genome), validationAccuracy: round(1 - best.fitness, 3), program: best.genome.prog.map((x) => [opName[x[0]], ...x.slice(1)]), depth: schedule(best.genome.prog).length, params: gBrain.params.length },
  genome: genomeScore, hand: { ...handScore, params: hand.params.length },
  verdict: genomeScore.longerLengths > handScore.longerLengths ? 'the evolved genome generalises to longer lengths better than the hand-written brain' : 'no length-generalisation advantage for the evolved genome yet',
};
console.log(`wrote ${writeResult(`-genome-reason${P.K === 4 ? '' : `-k${P.K}`}${P.inherit ? '-inherit' : ''}`, result)}: genome practised ${genomeScore.practisedLengths} / longer ${genomeScore.longerLengths}; hand practised ${handScore.practisedLengths} / longer ${handScore.longerLengths}`);
