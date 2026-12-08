// Attacks on the relay, run against scripts/dev-relay.mjs on 127.0.0.1 (never a real host):
// malformed and oversized updates, NaN tricks, lying headers, deep nesting, floods, queue
// exhaustion, and abuse of the collection and acknowledgement endpoints.
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const TOKEN = 'attack-relay-token-0123456789abcdef01234567';
const PORT = 9300 + Math.floor(Math.random() * 600);
const BASE = `http://127.0.0.1:${PORT}`;
let relay;

test.before(async () => {
  relay = spawn(process.execPath, [path.join(ROOT, 'scripts/dev-relay.mjs'), '--port', String(PORT), '--token', TOKEN], { stdio: ['ignore', 'pipe', 'inherit'] });
  await new Promise((resolve, reject) => {
    relay.stdout.on('data', (d) => { if (String(d).includes('local relay on')) resolve(); });
    relay.on('exit', () => reject(new Error('relay exited')));
  });
});
test.after(() => relay.kill());

const good = (o = {}) => ({ gen: 3, hemisphere: 'L', arm: 1, scale: 0.004, q: 'AAEC/w==', ...o });
const post = (body, ip, extra = {}) => fetch(`${BASE}/api/update`, {
  method: 'POST', body: typeof body === 'string' ? body : JSON.stringify(body),
  headers: { 'content-type': 'application/json', 'x-test-ip': ip, ...extra },
});
const auth = { authorization: `Bearer ${TOKEN}` };
const queued = async () => (await (await fetch(`${BASE}/api/updates`, { headers: auth })).json()).length;
let ipN = 0;
const ip = () => `10.9.${Math.floor(++ipN / 250)}.${ipN % 250}`;

test('malformed updates are refused with 400, never 500', async () => {
  const bad = [
    good({ arm: 64 }), good({ arm: '1' }), good({ hemisphere: 'l' }), good({ hemisphere: ['L'] }),
    good({ scale: 1 }), good({ scale: -0.1 }), good({ scale: 'NaN' }), good({ scale: null }),
    good({ gen: 2 ** 70 + 0.5 }), good({ gen: '3' }), good({ q: '' }), good({ q: 'A'.repeat(64_001) }),
    good({ q: '<script>' }), good({ q: ['AAEC'] }), [good()], 'true', '"x"', '1e309',
    '{"gen":3,"hemisphere":"L","arm":1,"scale":1e309,"q":"AAEC"}',
    '['.repeat(50_000) + ']'.repeat(50_000),
  ];
  for (const b of bad) {
    const r = await post(b, ip());
    assert.equal(r.status, 400, `expected 400 for ${String(typeof b === 'string' ? b : JSON.stringify(b)).slice(0, 60)}, got ${r.status}`);
  }
  assert.equal(await queued(), 0);
});

test('a lying content-length does not let an oversized body through', async () => {
  const r = await post(good({ q: 'A'.repeat(130_000) }), ip());
  assert.equal(r.status, 413);
  const huge = await post(JSON.stringify(good()).padEnd(200_000, ' '), ip());
  assert.equal(huge.status, 413);
});

test('only the five known fields are stored; extra fields and prototype keys are dropped', async () => {
  const r = await post('{"gen":3,"hemisphere":"L","arm":1,"scale":0.004,"q":"AAEC/w==","__proto__":{"admin":true},"evil":"<img src=x onerror=alert(1)>"}', ip());
  assert.equal(r.status, 202);
  const list = await (await fetch(`${BASE}/api/updates`, { headers: auth })).json();
  const stored = JSON.parse(list.at(-1).body);
  assert.deepEqual(Object.keys(stored).sort(), ['arm', 'gen', 'hemisphere', 'q', 'scale']);
  await fetch(`${BASE}/api/ack`, { method: 'POST', headers: auth, body: JSON.stringify({ keys: list.map((x) => x.key) }) });
});

test('a flood from one address is cut off after ten updates an hour', async () => {
  const me = ip();
  const codes = [];
  for (let i = 0; i < 14; i++) codes.push((await post(good(), me)).status);
  assert.deepEqual(codes.slice(0, 10), Array(10).fill(202));
  assert.deepEqual(codes.slice(10), [429, 429, 429, 429]);
});

test('collection and acknowledgement need the exact token', async () => {
  for (const h of [{}, { authorization: 'Bearer ' }, { authorization: `bearer ${TOKEN}` }, { authorization: TOKEN }, { authorization: `Bearer ${TOKEN.slice(0, -1)}` }]) {
    assert.equal((await fetch(`${BASE}/api/updates`, { headers: h })).status, 401, JSON.stringify(h));
    assert.equal((await fetch(`${BASE}/api/ack`, { method: 'POST', headers: h, body: '{"keys":["1"]}' })).status, 401);
  }
});

test('ack ignores injection strings, negatives and junk, and deletes only listed ids', async () => {
  const before = await queued();
  assert.ok(before >= 10);
  const r = await fetch(`${BASE}/api/ack`, { method: 'POST', headers: auth, body: JSON.stringify({ keys: ['1 OR 1=1', '-1', '0', '1.5', null, { id: 1 }, '1e3', "1); DELETE FROM updates; --"] }) });
  assert.equal(r.status, 200);
  assert.deepEqual(await r.json(), { deleted: 0 });
  assert.equal(await queued(), before);
  assert.equal((await fetch(`${BASE}/api/ack`, { method: 'POST', headers: auth, body: '{nope' })).status, 400);
  assert.equal((await fetch(`${BASE}/api/ack`, { method: 'POST', headers: auth, body: JSON.stringify({ keys: 'all' }) })).status, 200);
  assert.equal(await queued(), before);
});

test('the queue is capped: once full, new updates get 503 instead of growing storage', async () => {
  let n = await queued();
  // the collection endpoint returns at most 200, so count by filling until refused
  let refused = 0;
  for (let i = 0; i < 2_100 && refused === 0; i++) {
    const r = await post(good(), ip());
    if (r.status === 503) refused++;
    else { assert.equal(r.status, 202); n++; }
  }
  assert.equal(refused, 1, 'the relay never refused');
  assert.ok(n <= 2_000 + 10, `queue grew to ${n}`);
});

test('the live proxy only serves the four release files', async () => {
  for (const p of ['/live/..%2f..%2fetc/passwd', '/live/creature.bin%00.txt', '/live/NOTES.md', '/live/', '/live/CREATURE.BIN']) {
    const r = await fetch(`${BASE}${p}`);
    assert.equal(r.status, 404, p);
  }
  // URL parsing resolves dot segments before the worker sees them: this is the site itself.
  const dots = await fetch(`${BASE}/live/%2e%2e/index.html`);
  assert.match(dots.headers.get('content-type') || '', /text\/html/);
});
