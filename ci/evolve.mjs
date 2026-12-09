// One evolution job (one per seed in the day cycle's matrix).
// Takes the awake hemisphere, applies a random mutation, trains it for a fixed
// time budget on training blocks only, and writes a candidate for ci/select.mjs.
//
//   node ci/evolve.mjs --seed 2 --seconds 900 --out work/candidates
import fs from 'node:fs';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { args, loadStages, loadCreature, newCreature, bothExams, makeSampler, SETTINGS, WORK, log } from './common.mjs';

const a = args();
const seed = Number(a.seed || 1);
const seconds = Number(a.seconds || 60);
const outDir = path.resolve(a.out || path.join(WORK, 'candidates'));
fs.mkdirSync(outDir, { recursive: true });

const stages = loadStages();
const creature = loadCreature() || newCreature();
const { meta } = creature;
const stage = Math.min(meta.stage, stages.length - 1);
const rand = B.rng(seed * 7919 + meta.gen * 104729 + 1);
const pick = (arr) => arr[Math.floor(rand() * arr.length)];

let brain = B.cloneBrain(creature.hemis[meta.awake]);
const mutation = { seed, lr: pick(SETTINGS.learningRates), grew: null, widened: null };

// Capacity: non-control mutants widen every arm to the configured hidden size. Widening keeps the
// creature's predictions unchanged at birth, so it survives only if the extra units help on the
// secret exams. The widest arm stays within the relay's limit on one update's size.
if (seed > 1 && SETTINGS.hiddenSize && brain.cfg.H < SETTINGS.hiddenSize) {
  const from = brain.cfg.H;
  brain = B.widenArms(brain, SETTINGS.hiddenSize, rand);
  mutation.widened = { from, to: brain.cfg.H };
  log(`seed ${seed}: widened every arm from ${from} to ${brain.cfg.H} hidden units`);
}

// Seed 1 is the control: it never grows. Others sometimes split the arm the gate trusts most.
if (seed > 1 && brain.cfg.A < SETTINGS.maxArms && rand() < SETTINGS.growChance) {
  const sampler = makeSampler(stages, stage, 0, rand);
  const [, poss] = sampler(400);
  const usage = B.armUsage(brain, stages[stage].tokens, poss);
  const k = usage.indexOf(Math.max(...usage));
  brain = B.addArm(brain, k, rand, SETTINGS.growNoise);
  mutation.grew = { splitArm: k, arms: brain.cfg.A };
  log(`seed ${seed}: grew arm ${brain.cfg.A - 1} from arm ${k}`);
}

const trainer = new B.Trainer(brain, { lr: mutation.lr });
const sampler = makeSampler(stages, stage, SETTINGS.replayFrac, rand);
const t0 = Date.now();
let steps = 0, running = 0;
while ((Date.now() - t0) / 1000 < seconds) {
  const [toks, poss] = sampler(SETTINGS.batchSize);
  const l = trainer.step(toks, poss);
  running = steps === 0 ? l : running * 0.99 + l * 0.01;
  steps++;
  if (steps % 2000 === 0) log(`seed ${seed}: step ${steps}, train bpc ${(running / Math.LN2).toFixed(3)}`);
}

const fit = bothExams(brain, stages, stage);
log(`seed ${seed}: ${steps} steps, exam A ${fit.A.mean} bpc, exam B ${fit.B.mean} bpc`);
fs.writeFileSync(path.join(outDir, `candidate-${seed}.bin`), B.serializeCreature({ meta: { seed }, hemis: { X: brain } }));
fs.writeFileSync(path.join(outDir, `candidate-${seed}.json`), JSON.stringify({ ...mutation, steps, fitness: fit }));
