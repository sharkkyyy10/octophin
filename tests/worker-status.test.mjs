// GET /api/status: the page's first question ("is it born?") always gets a 200 answer, so an
// unborn creature produces no failed request; /live/* itself still answers 404 until then.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import worker from '../worker/index.js';
import { createD1 } from './helpers/d1.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const env = () => ({ DB: createD1(path.join(ROOT, 'worker/schema.sql')), ASSETS: { fetch: async () => new Response('x') }, RELAY_TOKEN: 't'.repeat(48) });
const call = (e, p) => worker.fetch(new Request(`https://octophin.example.workers.dev${p}`), e);

test('/api/status reports unborn with 200, and born with the release status', async (t) => {
  let born = false;
  let calls = 0;
  t.mock.method(globalThis, 'fetch', async (url) => {
    calls++;
    assert.ok(String(url).startsWith('https://github.com/sharkkyyy10/octophin/releases/latest/download/'));
    if (born && String(url).endsWith('/status.json')) return new Response('{"gen":4,"awake":"R"}', { status: 200 });
    if (String(url).endsWith('/garbage.json')) return new Response('nope', { status: 200 });
    return new Response('Not Found', { status: 404 });
  });
  const e = env();
  const r1 = await call(e, '/api/status');
  assert.equal(r1.status, 200);
  assert.deepEqual(await r1.json(), { born: false });
  assert.equal((await call(e, '/live/status.json')).status, 404);
  born = true;
  const r2 = await call(e, '/api/status');
  assert.equal(r2.status, 200);
  assert.deepEqual(await r2.json(), { born: true, status: { gen: 4, awake: 'R' } });
  assert.ok(calls >= 3);
});

test('/api/status passes a storage outage through as an error, never as unborn', async (t) => {
  t.mock.timers.enable({ apis: ['Date'], now: Date.now() + 10 * 60_000 }); // past the 60 s release cache
  t.mock.method(globalThis, 'fetch', async () => new Response('busy', { status: 503 }));
  const r = await call(env(), '/api/status');
  assert.equal(r.status, 502);
});
