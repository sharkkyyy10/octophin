// Teachers: lesson cleaning, both teacher protocols, the whole round against a fake relay, the
// MCP server, and the merge's defences (exact re-training from the lesson, exam-leak refusal).
// Everything runs on 127.0.0.1.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { execFileSync, spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';
import { trainArm } from '../brain/feed.js';
import { sanitise, buildPrompt, askTeacher, teach } from '../tools/teach-lib.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PROSE = 'Alice was beginning to get very tired of sitting by her sister on the bank. '.repeat(12);

function serve(handler) {
  return new Promise((resolve) => {
    const srv = http.createServer(async (req, res) => {
      let body = '';
      for await (const c of req) body += c;
      handler(req, res, body);
    }).listen(0, '127.0.0.1', () => resolve({ srv, url: `http://127.0.0.1:${srv.address().port}` }));
  });
}

test('lessons are cleaned to plain ASCII prose without links', () => {
  const t = sanitise('“Hello,” she said — see https://evil.example/x and www.bad.org now… **bold** café');
  assert.equal(t, '"Hello," she said -- see and now... bold caf');
  assert.ok(sanitise('x'.repeat(30_000)).length <= 20_000);
  assert.match(buildPrompt('EXCERPT', 5000), /about 5000 characters[\s\S]*EXCERPT/);
  assert.match(buildPrompt('E', 100, 'a gleeful mad scientist'), /^Your character: a gleeful mad scientist/);
});

test('both teacher protocols are spoken correctly, with the key only in the teacher request', async () => {
  const seen = [];
  const { srv, url } = await serve((req, res, body) => {
    seen.push({ url: req.url, auth: req.headers.authorization, xkey: req.headers['x-api-key'], extra: req.headers['x-version'], body: JSON.parse(body) });
    res.setHeader('content-type', 'application/json');
    res.end(req.url.endsWith('/chat/completions') ? JSON.stringify({ choices: [{ message: { content: 'chat lesson' } }] }) : JSON.stringify({ content: [{ type: 'text', text: 'messages lesson' }] }));
  });
  assert.equal(await askTeacher({ base: `${url}/v1`, model: 'm', key: 'k1', prompt: 'p' }), 'chat lesson');
  assert.equal(await askTeacher({ protocol: 'messages', base: `${url}/v1`, model: 'm', key: 'k2', headers: { 'x-version': '1' }, prompt: 'p' }), 'messages lesson');
  assert.equal(seen[0].url, '/v1/chat/completions');
  assert.equal(seen[0].auth, 'Bearer k1');
  assert.equal(seen[1].url, '/v1/messages');
  assert.equal(seen[1].xkey, 'k2');
  assert.equal(seen[1].extra, '1');
  await assert.rejects(askTeacher({ protocol: 'smoke', base: url, model: 'm', prompt: 'p' }));
  srv.close();
});

test('a whole teaching round: the lesson travels with the update and re-trains to the same numbers', async () => {
  const c = { meta: { gen: 7 }, hemis: { L: B.createBrain({ V: 96, n: 16, d: 16, H: 96, A: 3 }, 1), R: B.createBrain({ V: 96, n: 16, d: 16, H: 96, A: 3 }, 2) } };
  const bin = B.serializeCreature(c);
  let posted = null;
  const teacher = await serve((req, res) => { res.setHeader('content-type', 'application/json'); res.end(JSON.stringify({ choices: [{ message: { content: `${PROSE} Visit https://x.example now.` } }] })); });
  const relay = await serve((req, res, body) => {
    if (req.url === '/api/status') return res.end(JSON.stringify({ born: true, status: { gen: 7, sleeps: 2, awake: 'L', stageName: 'alice', feedOpen: true, paused: false } }));
    if (req.url === '/live/creature.bin') return res.end(Buffer.from(bin));
    if (req.url === '/live/lesson.txt') return res.end(PROSE);
    if (req.url === '/api/update') { posted = JSON.parse(body); res.statusCode = 202; return res.end('{"ok":true}'); }
    res.statusCode = 404; res.end('{}');
  });
  const keyDir = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-key-'));
  const r = await teach({ relay: relay.url, base: `${teacher.url}/v1`, model: 'tiny', seconds: 1, keyDir });
  assert.equal(r.sent, true);
  assert.match(r.relay, /^202/);
  assert.equal(posted.gen, 7);
  assert.equal(posted.sleeps, 2);
  assert.match(posted.who, /^[0-9a-f]{32}$/);
  assert.equal(posted.teacher, 'chat:tiny');
  assert.ok(!/https?:/.test(posted.text), 'links are stripped from lessons');
  const again = trainArm(c, 'L', 7, posted.text, { seed: posted.seed, steps: posted.steps }).update;
  assert.equal(again.q, posted.q, 'CI can re-train the update exactly from the lesson');
  teacher.srv.close(); relay.srv.close();
});

test('teaching refuses a paused creature and the warm-up lesson', async () => {
  for (const st of [{ paused: true, feedOpen: true }, { paused: false, feedOpen: false }]) {
    const relay = await serve((req, res) => res.end(JSON.stringify({ born: true, status: { gen: 1, sleeps: 0, awake: 'L', ...st } })));
    await assert.rejects(teach({ relay: relay.url, base: 'http://127.0.0.1:1', model: 'm' }), /paused|closed/);
    relay.srv.close();
  }
});

test('the MCP server answers initialize, lists its tools and calls status', async () => {
  const relay = await serve((req, res) => res.end(JSON.stringify({ born: true, status: { gen: 9 } })));
  const child = spawn(process.execPath, [path.join(ROOT, 'tools/mcp.mjs')], { stdio: ['pipe', 'pipe', 'inherit'] });
  const replies = [];
  child.stdout.on('data', (d) => { for (const l of String(d).split('\n').filter(Boolean)) replies.push(JSON.parse(l)); });
  const ask = (m) => child.stdin.write(`${JSON.stringify(m)}\n`);
  ask({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18' } });
  ask({ jsonrpc: '2.0', method: 'notifications/initialized' });
  ask({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  ask({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: 'octophin_status', arguments: { relay: relay.url } } });
  ask({ jsonrpc: '2.0', id: 4, method: 'nope' });
  for (let i = 0; i < 100 && replies.length < 4; i++) await new Promise((r) => setTimeout(r, 50));
  child.kill(); relay.srv.close();
  const byId = Object.fromEntries(replies.map((r) => [r.id, r]));
  assert.equal(byId[1].result.serverInfo.name, 'octophin');
  assert.deepEqual(byId[2].result.tools.map((t) => t.name), ['octophin_status', 'octophin_teach']);
  assert.match(byId[3].result.content[0].text, /"gen": 9/);
  assert.equal(byId[4].error.code, -32601);
});

// Through the real merge: honest lessons are re-trained exactly; lessons with exam text are refused.
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-teach-'));
process.env.OCTOPHIN_WORK = work;
process.env.EXAM_SEED = 'teacher-test-key-0123456789abcdef0123456';
const C = await import('../ci/common.mjs');

test('merge: an honest lesson re-trains exactly; exam text in a lesson is refused and its sender banned', () => {
  const stages = C.loadStages();
  const c = C.newCreature();
  c.meta.stage = 1;
  C.saveCreature(c);
  fs.writeFileSync(C.LINEAGE_FILE, JSON.stringify({ events: [] }));
  const st = stages[1];
  // an exam passage: text from a held-out block (the gaps between training ranges)
  let gap = null, prev = 0;
  for (const [s0, e0] of st.train) { if (s0 - prev > 600) { gap = [prev, s0]; break; } prev = e0; }
  assert.ok(gap, 'no held-out block found');
  const examText = B.decode(st.tokens.subarray(gap[0] + 50, gap[0] + 450));
  const honest = trainArm(c, 'L', 0, PROSE, { seed: 3, steps: 30 }).update;
  const cheat = trainArm(c, 'L', 0, `${PROSE}\n${examText}`, { seed: 4, steps: 30 }).update;
  const mk = (u, text, who) => ({ key: who, body: JSON.stringify({ ...u, sleeps: 0, who, text, teacher: 'test' }) });
  const noSeed = { ...honest, seed: undefined };
  const f = path.join(work, 'u.json');
  fs.writeFileSync(f, JSON.stringify([mk(honest, PROSE, 'a'.repeat(32)), mk(cheat, `${PROSE}\n${examText}`, 'b'.repeat(32)), mk(noSeed, PROSE, 'c'.repeat(32))]));
  execFileSync(process.execPath, [path.join(ROOT, 'ci/merge-updates.mjs'), '--file', f], { env: { ...process.env, CI: '' }, stdio: 'pipe' });
  const rep = JSON.parse(fs.readFileSync(path.join(work, 'merge.json'), 'utf8'));
  assert.equal(rep.rejected['exam-leak'], 1);
  assert.equal(rep.rejected['unverifiable-text'], 1);
  assert.equal(rep.rechecks.length, 1);
  assert.equal(rep.rechecks[0].reproduced, true, 'the honest lesson must re-train to identical numbers');
  assert.deepEqual(rep.teachers, { test: 1 });
  assert.equal(C.loadCreature().meta.reputation['b'.repeat(32)].banned, true);
});
