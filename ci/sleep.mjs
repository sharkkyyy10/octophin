// Dolphin sleep: one hemisphere rests while the other stays awake.
// The sleeping hemisphere replays every lesson seen so far (training blocks only) while
// learning from the awake hemisphere (distillation). If it is now at least as good on
// exam A and not worse on exam B, the hemispheres swap: the rested half wakes up.
//
//   node ci/sleep.mjs --seconds 1500
import fs from 'node:fs';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { isPaused, pause, surprise, markRepublish } from './pause.mjs';
import { args, loadStages, loadCreature, newCreature, saveCreature, loadLineage, saveLineage, bothExams, uniformSampler, asleepName, sample, SETTINGS, WORK, log } from './common.mjs';

const a = args();
const seconds = Number(a.seconds || 60);
const stages = loadStages();
const creature = loadCreature() || newCreature();
const { meta } = creature;
const stage = Math.min(meta.stage, stages.length - 1);
if (isPaused(meta)) {
  log(`paused since generation ${meta.paused.gen} (${meta.paused.reason}); sleep changes nothing`);
  markRepublish(WORK);
  process.exit(0);
}
const awakeName = meta.awake, sleepName = asleepName(meta);
const teacher = creature.hemis[awakeName];
const sleeper = creature.hemis[sleepName];
const rand = B.rng(meta.gen * 31 + meta.sleeps * 17 + 5);

const before = bothExams(sleeper, stages, stage);
const awakeFit = bothExams(teacher, stages, stage);
log(`sleeping ${sleepName}: A ${before.A.mean} bpc; awake ${awakeName}: A ${awakeFit.A.mean} bpc`);

const trainer = new B.Trainer(sleeper, { lr: SETTINGS.sleepLr });
const sampler = uniformSampler(stages, stage, rand);
const t0 = Date.now();
let steps = 0;
while ((Date.now() - t0) / 1000 < seconds) {
  const [toks, poss] = sampler(SETTINGS.batchSize);
  trainer.step(toks, poss, { teacher, alpha: SETTINGS.sleepAlpha });
  steps++;
}
const after = bothExams(sleeper, stages, stage);
log(`after ${steps} dream steps: A ${after.A.mean}, B ${after.B.mean} bpc`);

let outcome;
if (after.A.mean <= awakeFit.A.mean && after.B.mean <= awakeFit.B.mean + SETTINGS.examBTolerance) {
  meta.awake = sleepName;
  outcome = 'woke-swapped';
} else if (after.A.mean > awakeFit.A.mean + 1.0) {
  // the sleeper is hopelessly behind (a very young creature): give it a copy of the awake brain
  creature.hemis[sleepName] = B.cloneBrain(teacher);
  outcome = 'woke-cloned';
} else {
  outcome = 'woke-kept';
}
meta.sleeps += 1;

const nowAwake = bothExams(creature.hemis[meta.awake], stages, stage);
const mergeFile = path.join(WORK, 'merge.json');
const lineage = loadLineage();
const spoken = sample(creature.hemis[meta.awake], meta.sleeps);
lineage.events.push({
  gen: meta.gen, time: new Date().toISOString(), event: 'sleep', outcome, stage, stageName: stages[stage].name,
  sleeper: sleepName, steps, before: before.A.mean, after: after.A.mean, awakeFitness: awakeFit.A.mean, nowAwake: meta.awake,
  fitness: nowAwake.A, report: nowAwake.B,
  browserMerge: fs.existsSync(mergeFile) ? JSON.parse(fs.readFileSync(mergeFile, 'utf8')) : null,
  sample: spoken,
});
// The first night on a new lesson consolidates a lot by design (measured live on alice: 3.550 ->
// 2.806 bits/char), so, like the first generation and the first merge, it is exempt.
const firstNight = !lineage.events.some((e) => e.event === 'sleep' && e.stage === stage);
const why = surprise({ beforeB: awakeFit.B.mean, afterB: nowAwake.B.mean, sample: spoken, warmup: stages[stage].warmup, firstOnLesson: firstNight, jump: SETTINGS.pauseJump });
if (why) {
  pause(meta, { reason: why, gen: meta.gen, beforeB: awakeFit.B.mean, afterB: nowAwake.B.mean });
  lineage.events.push({ gen: meta.gen, time: new Date().toISOString(), event: 'paused', stage, stageName: stages[stage].name, reason: why });
  log(`PAUSED: ${why}; a person must resume it`);
}
log(`sleep outcome: ${outcome}; awake hemisphere is now ${meta.awake}`);
saveCreature(creature);
saveLineage(lineage);
fs.writeFileSync(path.join(WORK, 'tag.txt'), `gen-${meta.gen}-night-${meta.sleeps}`);
fs.writeFileSync(path.join(WORK, 'release-notes.md'),
  `Night ${meta.sleeps}: hemisphere ${sleepName} slept (exam A ${before.A.mean} → ${after.A.mean} bits/char), outcome **${outcome}**. Awake now: ${meta.awake}.\n`);
