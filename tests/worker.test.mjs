// The edge worker: relay validation, per-IP limits, queue cap, auth, ack, the /live proxy
// to the latest GitHub Release, and the static-site fallback.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import worker from '../worker/index.js';
import { createD1 } from './helpers/d1.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TOKEN = 't'.repeat(48);
const ASSETS = {
  fetch: async (req) => {
    const p = new URL(req.url).pathname;
    return p === '/index.html' || p === '/' ? new Response('<!doctype html><title>Octophin</title>', { headers: { 'content-type': 'text/html' } }) : new Response('nope', { status: 404 });
  },
};
const envWith = (extra = {}) => ({ DB: createD1(path.join(ROOT, 'worker/schema.sql')), ASSETS, RELAY_TOKEN: TOKEN, ...extra });
const call = (env, p, init = {}) => worker.fetch(new Request(`https://octophin.example.workers.dev${p}`, init), env);
const update = (o = {}) => JSON.stringify({ gen: 3, hemisphere: 'L', arm: 1, scale: 0.004, q: 'AAEC/w==', ...o });
const post = (body, ip = '1.2.3.4') => ({ method: 'POST', body, headers: { 'content-type': 'application/json', 'cf-connecting-ip': ip } });
const auth = { authorization: `Bearer ${TOKEN}` };

test('health checks', async () => {
  const env = envWith();
  assert.equal(await (await call(env, '/healthz')).text(), 'ok');
  assert.deepEqual(await (await call(env, '/api/health')).json(), { db: 'ok' });
});

test('valid updates are queued; malformed ones are refused', async () => {
  const env = envWith();
  assert.equal((await call(env, '/api/update', post(update()))).status, 202);
  for (const bad of ['{nope', update({ hemisphere: 'X' }), update({ arm: -1 }), update({ arm: 1.5 }), update({ scale: 0 }), update({ scale: 'big' }), update({ q: 'not base64!' }), update({ gen: -1 }), 'null']) {
    assert.equal((await call(env, '/api/update', post(bad))).status, 400, bad);
  }
  assert.equal((await call(env, '/api/update', post('x'.repeat(130000)))).status, 413);
  const list = await (await call(env, '/api/updates', { headers: auth })).json();
  assert.equal(list.length, 1);
  assert.deepEqual(JSON.parse(list[0].body), JSON.parse(update()));
});

test('each address gets ten updates an hour', async () => {
  const env = envWith();
  for (let i = 0; i < 10; i++) assert.equal((await call(env, '/api/update', post(update(), '9.9.9.9'))).status, 202);
  assert.equal((await call(env, '/api/update', post(update(), '9.9.9.9'))).status, 429);
  assert.equal((await call(env, '/api/update', post(update(), '8.8.8.8'))).status, 202);
});

test('collection needs the relay token, and acknowledged updates disappear', async () => {
  const env = envWith();
  for (let i = 0; i < 3; i++) await call(env, '/api/update', post(update({ arm: i }), `10.0.0.${i}`));
  assert.equal((await call(env, '/api/updates')).status, 401);
  assert.equal((await call(env, '/api/updates', { headers: { authorization: 'Bearer wrong' } })).status, 401);
  assert.equal((await call(envWith({ RELAY_TOKEN: undefined }), '/api/updates', { headers: auth })).status, 503);
  const list = await (await call(env, '/api/updates', { headers: auth })).json();
  assert.equal(list.length, 3);
  const ack = await call(env, '/api/ack', { method: 'POST', headers: { ...auth, 'content-type': 'application/json' }, body: JSON.stringify({ keys: [list[0].key, list[1].key, 'junk'] }) });
  assert.deepEqual(await ack.json(), { deleted: 2 });
  assert.equal((await (await call(env, '/api/updates', { headers: auth })).json()).length, 1);
});

test('/live serves the newest release file and reports "not born yet" before the first one', async (t) => {
  const seen = [];
  t.mock.method(globalThis, 'fetch', async (url) => {
    seen.push(String(url));
    if (String(url).endsWith('/status.json')) return new Response('{"gen":7}', { status: 200 });
    return new Response('Not Found', { status: 404 });
  });
  const env = envWith();
  const ok = await call(env, '/live/status.json');
  assert.equal(ok.status, 200);
  assert.deepEqual(await ok.json(), { gen: 7 });
  assert.equal(seen[0], 'https://github.com/sharkkyyy10/octophin/releases/latest/download/status.json');
  assert.equal((await call(env, '/live/lineage.json')).status, 404);
  assert.equal((await call(env, '/live/../../secrets')).status, 404);
  assert.equal((await call(env, '/live/other.txt')).status, 404);
});

test('static site with single-page fallback for HTML routes only', async () => {
  const env = envWith();
  assert.equal((await call(env, '/')).status, 200);
  assert.equal((await call(env, '/lineage', { headers: { accept: 'text/html' } })).status, 200);
  assert.equal((await call(env, '/missing.js')).status, 404);
  assert.equal((await call(env, '/api/nothing')).status, 404);
});
