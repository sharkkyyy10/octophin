// Natural selection. Every candidate is re-examined on this machine (job reports are
// never trusted). The best one on exam A wins only if it beats the parent on A by at
// least selectMinGain and is not worse on exam B by more than examBTolerance.
// Also decides when the creature has mastered its current lesson and moves on.
//
//   node ci/select.mjs --candidates work/candidates
import fs from 'node:fs';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { isPaused, pause, surprise, markRepublish } from './pause.mjs';
import { args, loadStages, loadCreature, newCreature, saveCreature, loadLineage, saveLineage, bothExams, sample, gateNoise, SETTINGS, WORK, log } from './common.mjs';

const a = args();
const dir = path.resolve(a.candidates || path.join(WORK, 'candidates'));
const stages = loadStages();
const creature = loadCreature() || newCreature();
const { meta } = creature;
const lineage = loadLineage();
const stage = Math.min(meta.stage, stages.length - 1);

if (isPaused(meta)) {
  log(`paused since generation ${meta.paused.gen} (${meta.paused.reason}); selection changes nothing`);
  markRepublish(WORK);
  process.exit(0);
}

const parent = bothExams(creature.hemis[meta.awake], stages, stage);
log('parent exam A', parent.A.mean, 'exam B', parent.B.mean);

const candidates = fs.existsSync(dir)
  ? fs.readdirSync(dir).filter((f) => /^candidate-\d+\.json$/.test(f)).map((f) => {
      const info = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
      return { info, file: path.join(dir, f.replace(/\.json$/, '.bin')) };
    }).filter((c) => fs.existsSync(c.file))
  : [];

const checked = [];
for (const c of candidates) {
  const child = B.deserializeCreature(fs.readFileSync(c.file)).hemis.X;
  checked.push({ ...c, child, fit: bothExams(child, stages, stage) });
}
checked.sort((x, y) => x.fit.A.mean - y.fit.A.mean);

let event = 'stillborn', winner = null, fit = parent;
for (const c of checked) {
  // the decision sees the gain on exam A through a little keyed noise (see gateNoise)
  const betterA = parent.A.mean - c.fit.A.mean + gateNoise(`select:${meta.gen}:${c.info.seed}`) >= SETTINGS.selectMinGain;
  const okB = c.fit.B.mean <= parent.B.mean + SETTINGS.examBTolerance;
  if (betterA && okB) { winner = c; break; }
}
if (winner) {
  creature.hemis[meta.awake] = winner.child;
  event = winner.info.grew || winner.info.widened ? 'grew' : 'evolved';
  fit = winner.fit;
}

meta.gen += 1;
const mergeFile = path.join(WORK, 'merge.json');
const merge = fs.existsSync(mergeFile) ? JSON.parse(fs.readFileSync(mergeFile, 'utf8')) : null;
const awake = creature.hemis[meta.awake];
const entry = {
  gen: meta.gen, time: new Date().toISOString(), event, stage, stageName: stages[stage].name,
  hemisphere: meta.awake, arms: awake.cfg.A, params: awake.params.length,
  fitness: fit.A, report: fit.B, parentFitness: parent.A.mean, parentReport: parent.B.mean,
  mutation: winner ? { seed: winner.info.seed, lr: winner.info.lr, grew: winner.info.grew, widened: winner.info.widened || null, steps: winner.info.steps } : null,
  candidates: checked.map((c) => ({ seed: c.info.seed, lr: c.info.lr, grew: !!c.info.grew, steps: c.info.steps, A: c.fit.A.mean, B: c.fit.B.mean })),
  browserMerge: merge,
  sample: sample(awake, meta.gen),
};
const firstOnLesson = !lineage.events.some((e) => e.stage === stage && e.fitness && e.event !== 'sleep');
lineage.events.push(entry);
const why = surprise({ beforeB: parent.B.mean, afterB: fit.B.mean, sample: entry.sample, warmup: stages[stage].warmup, firstOnLesson, jump: SETTINGS.pauseJump });
if (why) {
  pause(meta, { reason: why, gen: meta.gen, beforeB: parent.B.mean, afterB: fit.B.mean });
  lineage.events.push({ gen: meta.gen, time: new Date().toISOString(), event: 'paused', stage, stageName: stages[stage].name, reason: why });
  log(`PAUSED: ${why} (exam B ${parent.B.mean} -> ${fit.B.mean}); a person must resume it`);
}
log(`generation ${meta.gen}: ${event}, exam A ${fit.A.mean}, exam B ${fit.B.mean} bpc, ${awake.cfg.A} arms`);

// Lesson mastery: if exam A on the current lesson stopped improving for a while, move on.
const recent = lineage.events.filter((e) => e.stage === stage && e.fitness && e.fitness.perStage).map((e) => e.fitness.perStage[stage]);
if (!why && recent.length >= SETTINGS.plateauGens + 1 && stage < stages.length - 1) {
  const gain = recent[recent.length - 1 - SETTINGS.plateauGens] - recent[recent.length - 1];
  if (gain < SETTINGS.plateauDelta) {
    meta.stage = stage + 1;
    lineage.events.push({ gen: meta.gen, time: new Date().toISOString(), event: 'new-stage', stage: meta.stage, stageName: stages[meta.stage].name });
    log(`lesson mastered; moving on to "${stages[meta.stage].name}"`);
  }
}

saveCreature(creature);
saveLineage(lineage);
fs.writeFileSync(path.join(WORK, 'tag.txt'), `gen-${meta.gen}`);
fs.writeFileSync(path.join(WORK, 'release-notes.md'),
  `Generation ${meta.gen}: **${event}**\n\n- lesson: ${stages[stage].name}\n- exam A: ${fit.A.mean} bits/char (parent ${parent.A.mean})\n- exam B: ${fit.B.mean} bits/char (parent ${parent.B.mean})\n- arms: ${awake.cfg.A}, parameters: ${awake.params.length}\n- awake hemisphere: ${meta.awake}\n\n\`\`\`\n${entry.sample}\n\`\`\`\n`);
