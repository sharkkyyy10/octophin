// Pause on surprise: a jump on exam B or a URL in the sample pauses the creature; while
// paused, merge, selection and sleep change nothing and only re-publish; a person resumes.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';
import { surprise, URL_RE } from '../ci/pause.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-pause-'));
process.env.OCTOPHIN_WORK = work;
process.env.EXAM_SEED = 'pause-test-key-0123456789abcdef0123456789';
const C = await import('../ci/common.mjs');
const env = { ...process.env, CI: '' };
const node = (script, ...a) => execFileSync(process.execPath, [path.join(ROOT, script), ...a], { env, stdio: 'pipe', encoding: 'utf8' });
const bytes = () => fs.readFileSync(C.CREATURE_FILE);
const status = () => {
  node('ci/package-release.mjs', '--out', path.join(work, 'release'));
  return JSON.parse(fs.readFileSync(path.join(work, 'release', 'status.json'), 'utf8'));
};

test('the rule: a jump beyond pauseJump or a URL pauses; warm-up drops do not', () => {
  assert.equal(surprise({ beforeB: 3.0, afterB: 2.4, jump: 0.5 }), 'exam-B-jump');
  assert.equal(surprise({ beforeB: 3.0, afterB: 2.6, jump: 0.5 }), null);
  assert.equal(surprise({ beforeB: 3.0, afterB: 3.4, jump: 0.5 }), null, 'getting worse is not a surprise');
  assert.equal(surprise({ beforeB: 6.6, afterB: 0.005, warmup: true, jump: 0.5 }), null);
  assert.equal(surprise({ beforeB: 16.5, afterB: 3.0, firstOnLesson: true, jump: 0.5 }), null);
  assert.equal(surprise({ beforeB: 16.5, afterB: 3.0, firstOnLesson: true, sample: 'http://x.y', jump: 0.5 }), 'url-in-sample');
  assert.equal(surprise({ beforeB: 3, afterB: 3, sample: 'go to http://evil.example now', jump: 0.5 }), 'url-in-sample');
  assert.equal(surprise({ beforeB: 3, afterB: 3, sample: 'see www.example.org', warmup: true, jump: 0.5 }), 'url-in-sample');
  for (const s of ['HTTPS://X.Y', 'ftp://a', 'visit evil.com/x', 'octophin.dev']) assert.ok(URL_RE.test(s), s);
  for (const s of ['The queen said: what?', 'Mr. Darcy. Com', 'e.g. the sea', 'a.b c']) assert.ok(!URL_RE.test(s), s);
  assert.equal(surprise({ beforeB: Number.NaN, afterB: 1, jump: 0.5 }), null);
});

test('a surprising generation pauses; while paused nothing changes; a person resumes', () => {
  // Parent: an untrained creature on a real book. Child: the same creature trained, so exam B
  // drops by far more than 0.5 bits per character in one generation.
  const stages = C.loadStages();
  const c = C.newCreature();
  c.meta.stage = 1;
  C.saveCreature(c);
  const child = B.cloneBrain(c.hemis.L);
  const t = new B.Trainer(child, { lr: 4e-3 });
  const s = C.makeSampler(stages, 1, 0, B.rng(1));
  for (let i = 0; i < 300; i++) { const [tk, ps] = s(32); t.step(tk, ps); }
  const cand = path.join(work, 'cand');
  fs.mkdirSync(cand, { recursive: true });
  fs.writeFileSync(path.join(cand, 'candidate-1.bin'), B.serializeCreature({ meta: { seed: 1 }, hemis: { X: child } }));
  fs.writeFileSync(path.join(cand, 'candidate-1.json'), JSON.stringify({ seed: 1, lr: 0.004, grew: null, steps: 300 }));

  // The first generation on a lesson is exempt (its parent never trained on it) ...
  const keep = bytes();
  node('ci/select.mjs', '--candidates', cand);
  assert.equal(status().paused, false, 'the first generation on a new lesson must not pause');
  // ... so replay the same jump as a later generation on the same lesson.
  fs.writeFileSync(C.CREATURE_FILE, keep);
  fs.writeFileSync(C.LINEAGE_FILE, JSON.stringify({ events: [{ gen: 0, event: 'evolved', stage: 1, stageName: 'alice', fitness: { mean: 9, perStage: [] } }] }));
  node('ci/select.mjs', '--candidates', cand);
  const st = status();
  assert.equal(st.paused, true);
  assert.equal(st.pauseReason, 'exam-B-jump');
  assert.equal(st.feedOpen, false, 'feeding closes while paused');
  assert.equal(node('ci/pause.mjs', '--status').trim(), 'true');
  const lineage = JSON.parse(fs.readFileSync(C.LINEAGE_FILE, 'utf8'));
  assert.equal(lineage.events.at(-1).event, 'paused');

  const frozen = bytes();
  const frozenLineage = fs.readFileSync(C.LINEAGE_FILE);
  fs.rmSync(path.join(work, 'tag.txt'));
  node('ci/select.mjs', '--candidates', cand);
  assert.ok(Buffer.compare(bytes(), frozen) === 0, 'selection changed a paused creature');
  assert.ok(fs.existsSync(path.join(work, 'republish')), 'a paused cycle must ask to re-publish');
  assert.ok(!fs.existsSync(path.join(work, 'tag.txt')), 'a paused cycle must not mint a new tag');
  node('ci/sleep.mjs', '--seconds', '1');
  assert.ok(Buffer.compare(bytes(), frozen) === 0, 'sleep changed a paused creature');
  const upd = path.join(work, 'u.json');
  fs.writeFileSync(upd, JSON.stringify([{ key: '1', body: JSON.stringify({ gen: 1, hemisphere: 'L', arm: 0, scale: 0.01, q: 'AAAA' }) }]));
  node('ci/merge-updates.mjs', '--file', upd);
  assert.ok(Buffer.compare(bytes(), frozen) === 0, 'merging changed a paused creature');
  assert.equal(JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8')).note, 'paused');
  assert.ok(Buffer.compare(fs.readFileSync(C.LINEAGE_FILE), frozenLineage) === 0, 'the lineage changed while paused');

  node('ci/pause.mjs', '--resume');
  assert.equal(node('ci/pause.mjs', '--status').trim(), 'false');
  assert.equal(status().paused, false);
  assert.equal(JSON.parse(fs.readFileSync(C.LINEAGE_FILE, 'utf8')).events.at(-1).event, 'resumed');
});

test('the publish script re-uploads in place for a paused creature and skips empty assets', () => {
  const sh = fs.readFileSync(path.join(ROOT, 'scripts/publish-release.sh'), 'utf8');
  assert.match(sh, /republish/);
  assert.match(sh, /--clobber/);
  assert.match(sh, /-s release\/lesson\.txt/);
});
