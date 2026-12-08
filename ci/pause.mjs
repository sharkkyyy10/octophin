// Pause on surprise. A cycle that sees exam B improve by more than `pauseJump` bits per
// character in one step, or a sample that contains a URL, pauses the creature. While it is
// paused, merging, selection and sleep change nothing and the cycles only re-publish it.
// Only a person resumes it: the day-cycle workflow run by hand with `resume: true`.
//
//   node ci/pause.mjs --status    prints true or false for the creature in the work folder
//   node ci/pause.mjs --resume    clears the pause and records a "resumed" lineage event
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const URL_RE = /\b(?:https?|ftp):\/\/|\bwww\.[a-z0-9-]+\.[a-z]{2,}|\b[a-z0-9-]+\.(?:com|org|net|io|dev|app|ai|xyz)\b\/?/i;

// The reason to pause, or null. The jump rule is skipped where a big drop is expected:
//   * on the warm-up lesson, examined on its own training text (generation 1 measured
//     6.6 -> 0.005 bits/char: memorisation, not a surprise);
//   * on the first generation of a new lesson, whose parent never trained on it (measured:
//     the warm-up creature scored 16.5 bits/char on alice and its first alice child 3.0).
// The URL rule always applies.
export function surprise({ beforeB, afterB, sample = '', warmup = false, firstOnLesson = false, jump = 0.5 }) {
  if (typeof sample === 'string' && URL_RE.test(sample)) return 'url-in-sample';
  if (!warmup && !firstOnLesson && Number.isFinite(beforeB) && Number.isFinite(afterB) && beforeB - afterB > jump) return 'exam-B-jump';
  return null;
}

export function isPaused(meta) {
  return !!(meta && meta.paused);
}

export function pause(meta, info) {
  meta.paused = { ...info, time: new Date().toISOString() };
  return meta.paused;
}

// Paused cycles publish nothing new: they ask publish-release.sh to re-upload the same creature.
export function markRepublish(work) {
  fs.mkdirSync(work, { recursive: true });
  fs.writeFileSync(path.join(work, 'republish'), 'paused\n');
}

async function main() {
  const C = await import('./common.mjs');
  const flag = process.argv[2];
  const creature = C.loadCreature();
  if (flag === '--status') {
    process.stdout.write(creature && isPaused(creature.meta) ? 'true\n' : 'false\n');
    return;
  }
  if (flag === '--resume') {
    if (!creature || !isPaused(creature.meta)) { C.log('not paused; nothing to resume'); return; }
    const was = creature.meta.paused;
    delete creature.meta.paused;
    const lineage = C.loadLineage();
    lineage.events.push({ gen: creature.meta.gen, time: new Date().toISOString(), event: 'resumed', stage: creature.meta.stage, stageName: '', reason: was.reason });
    C.saveCreature(creature);
    C.saveLineage(lineage);
    C.log(`resumed after "${was.reason}" (paused at generation ${was.gen})`);
    return;
  }
  console.error('usage: pause.mjs --status | --resume');
  process.exit(2);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
