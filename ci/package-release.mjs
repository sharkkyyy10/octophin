// Packages the creature for a GitHub Release. The live site reads the newest release
// through the edge worker's /live/* routes, so CI never needs Cloudflare credentials.
//
//   node ci/package-release.mjs --out release
import fs from 'node:fs';
import path from 'node:path';
import * as B from '../brain/brain.js';
import { args, loadStages, loadCreature, loadLineage, lessonText, CREATURE_FILE, LINEAGE_FILE, SETTINGS, WORK, log } from './common.mjs';

const a = args();
const out = path.resolve(a.out || 'release');
fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(out, { recursive: true });

const creature = loadCreature();
if (!creature) throw new Error(`no creature at ${CREATURE_FILE}`);
const { meta } = creature;
const stages = loadStages();
const stage = Math.min(meta.stage, stages.length - 1);
const st = stages[stage];
const lineage = loadLineage();
const last = [...lineage.events].reverse().find((e) => e.fitness);

fs.copyFileSync(CREATURE_FILE, path.join(out, 'creature.bin'));
const archiveFile = path.join(WORK, 'genome-archive.json');
if (fs.existsSync(archiveFile)) fs.copyFileSync(archiveFile, path.join(out, 'genome-archive.json'));
if (fs.existsSync(LINEAGE_FILE)) fs.copyFileSync(LINEAGE_FILE, path.join(out, 'lineage.json'));
else fs.writeFileSync(path.join(out, 'lineage.json'), JSON.stringify({ events: [] }));
const feedOpen = !st.warmup;
fs.writeFileSync(path.join(out, 'lesson.txt'), feedOpen ? lessonText(st, SETTINGS.lessonChars, B.rng(meta.gen * 13 + meta.sleeps * 7 + 3)) : '');
fs.writeFileSync(path.join(out, 'status.json'), JSON.stringify({
  name: meta.name, gen: meta.gen, sleeps: meta.sleeps, awake: meta.awake, stage, stageName: st.name,
  stages: stages.map((s) => ({ name: s.name, warmup: s.warmup })),
  arms: creature.hemis[meta.awake].cfg.A, params: creature.hemis[meta.awake].params.length,
  examA: last ? last.fitness.mean : null, examB: last && last.report ? last.report.mean : null,
  paused: !!meta.paused, pauseReason: meta.paused ? meta.paused.reason : null,
  feedOpen, browserSeconds: SETTINGS.browserSeconds, time: new Date().toISOString(),
}));
const notes = path.join(WORK, 'release-notes.md');
fs.writeFileSync(path.join(out, 'NOTES.md'), fs.existsSync(notes) ? fs.readFileSync(notes, 'utf8') : `Generation ${meta.gen}\n`);
log(`packaged gen ${meta.gen} (${st.name}, feeding ${feedOpen ? 'open' : 'closed'}) into ${out}`);
