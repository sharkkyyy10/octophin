// The genome species beside the creature: it evolves on training text, records itself in the
// lineage, carries its archive from night to night, and waits while the creature is paused.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-genome-'));
process.env.OCTOPHIN_WORK = work;
process.env.EXAM_SEED = 'genome-cycle-test-key-0123456789abcdef01';
const C = await import('../ci/common.mjs');
const run = () => execFileSync(process.execPath, [path.join(ROOT, 'ci/genome-cycle.mjs'), '--seconds', '9', '--candidate', '1'], { env: { ...process.env, CI: '' }, stdio: 'pipe', encoding: 'utf8' });

test('two nights: the archive persists and grows, and each night is a lineage event', () => {
  const c = C.newCreature();
  c.meta.stage = 1;
  C.saveCreature(c);
  fs.writeFileSync(C.LINEAGE_FILE, JSON.stringify({ events: [] }));
  run();
  const a1 = JSON.parse(fs.readFileSync(path.join(work, 'genome-archive.json'), 'utf8'));
  assert.equal(a1.generation, 1);
  assert.equal(a1.lesson, 'alice');
  assert.ok(a1.elites.length >= 1);
  run();
  const a2 = JSON.parse(fs.readFileSync(path.join(work, 'genome-archive.json'), 'utf8'));
  assert.equal(a2.generation, 2);
  assert.ok(a2.elites.length >= a1.elites.length);
  const events = JSON.parse(fs.readFileSync(C.LINEAGE_FILE, 'utf8')).events.filter((e) => e.event === 'genome');
  assert.equal(events.length, 2);
  assert.ok(Number.isFinite(events[1].examB) && Number.isFinite(events[1].validation));
  assert.ok(events[1].candidates >= 1);
});

test('a paused creature pauses the genome species; the warm-up lesson does not start it', () => {
  const before = fs.readFileSync(path.join(work, 'genome-archive.json'), 'utf8');
  const c = C.loadCreature();
  c.meta.paused = { reason: 'test', gen: 0 };
  C.saveCreature(c);
  assert.match(run(), /paused/);
  assert.equal(fs.readFileSync(path.join(work, 'genome-archive.json'), 'utf8'), before);
  delete c.meta.paused;
  c.meta.stage = 0;
  C.saveCreature(c);
  assert.match(run(), /warm-up/);
});
