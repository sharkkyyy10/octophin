// The optional fields that make an update checkable (contributor key, seed, steps, nights):
// accepted in strict formats only, stored, and never required.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import worker from '../worker/index.js';
import { createD1 } from './helpers/d1.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TOKEN = 't'.repeat(48);
const env = () => ({ DB: createD1(path.join(ROOT, 'worker/schema.sql')), ASSETS: { fetch: async () => new Response('x') }, RELAY_TOKEN: TOKEN });
const call = (e, p, init) => worker.fetch(new Request(`https://octophin.example.workers.dev${p}`, init), e);
const post = (o, ip = '1.1.1.1') => ({ method: 'POST', body: JSON.stringify({ gen: 3, hemisphere: 'L', arm: 1, scale: 0.004, q: 'AAEC/w==', ...o }), headers: { 'cf-connecting-ip': ip } });

test('checkable updates are stored with their key, seed, steps and nights', async () => {
  const e = env();
  const extra = { who: 'a'.repeat(32), seed: 123456, steps: 900, sleeps: 2 };
  assert.equal((await call(e, '/api/update', post(extra))).status, 202);
  const [row] = await (await call(e, '/api/updates', { headers: { authorization: `Bearer ${TOKEN}` } })).json();
  assert.deepEqual(JSON.parse(row.body), { gen: 3, hemisphere: 'L', arm: 1, scale: 0.004, q: 'AAEC/w==', ...extra });
});

test('bad optional fields are refused', async () => {
  const e = env();
  let i = 0;
  for (const bad of [{ who: 'A'.repeat(32) }, { who: 'a'.repeat(31) }, { who: 5 }, { seed: -1 }, { seed: 2 ** 32 }, { seed: 1.5 }, { steps: 0 }, { steps: 2_000_000 }, { sleeps: -1 }, { sleeps: 'x' }]) {
    assert.equal((await call(e, '/api/update', post(bad, `2.2.2.${i++}`))).status, 400, JSON.stringify(bad));
  }
});

test('teacher lessons: stored with their label; bad text, labels and unverifiable lessons are refused', async () => {
  const e = env();
  const lesson = 'The sea is wide and the night is long. '.repeat(10);
  const ok = { who: 'c'.repeat(32), seed: 7, steps: 300, text: lesson, teacher: 'local:small-model' };
  assert.equal((await call(e, '/api/update', post(ok, '3.3.3.1'))).status, 202);
  const [row] = await (await call(e, '/api/updates', { headers: { authorization: `Bearer ${TOKEN}` } })).json();
  const stored = JSON.parse(row.body);
  assert.equal(stored.text, lesson);
  assert.equal(stored.teacher, 'local:small-model');
  let i = 0;
  for (const bad of [
    { ...ok, text: 'too short' }, { ...ok, text: 'x'.repeat(20_001) }, { ...ok, text: `${lesson}é` }, { ...ok, text: `${lesson}\t` },
    { ...ok, teacher: '<script>' }, { ...ok, teacher: 'a'.repeat(49) }, { ...ok, teacher: ' spaced' },
    { text: lesson }, { ...ok, seed: undefined }, { ...ok, who: undefined },
  ]) assert.equal((await call(e, '/api/update', post(bad, `4.4.4.${i++}`))).status, 400, JSON.stringify(bad).slice(0, 80));
});
