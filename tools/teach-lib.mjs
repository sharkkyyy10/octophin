// Teachers: anyone can let a language model of their choice write lessons for Octophin. The
// teacher runs on the contributor's machine (a local model server or any hosted API they
// choose); their key never leaves the machine. One arm learns from the lesson locally, and the
// update goes to the relay with the lesson text, so CI can re-train it exactly. The usual exam
// gate decides whether it is kept, and lessons that copy exam text are refused.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import * as B from '../brain/brain.js';
import { trainArm } from '../brain/feed.js';

export const DEFAULT_RELAY = 'https://octophin.shantpaulchanditala.workers.dev';
export const MAX_LESSON = 20_000;

// Plain ASCII prose only: typographic marks mapped, other characters dropped, web links removed
// (a link in the creature's own writing would pause it).
export function sanitise(text) {
  return String(text || '')
    .replace(/\r\n?/g, '\n')
    .replace(/[‘’‚′]/g, "'")
    .replace(/[“”„″]/g, '"')
    .replace(/[–]/g, '-')
    .replace(/[—―]/g, '--')
    .replace(/…/g, '...')
    .replace(/\b(?:https?|ftp):\/\/\S+/gi, '')
    .replace(/\bwww\.\S+/gi, '')
    .replace(/[`*_#>|]+/g, ' ')
    .replace(/\t/g, ' ')
    .replace(/[^\n\x20-\x7E]/g, '')
    .replace(/[ ]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
    .slice(0, MAX_LESSON);
}

export function buildPrompt(excerpt, chars, persona = '') {
  return [
    ...(persona ? [`Your character: ${String(persona).slice(0, 300)}`] : []),
    'You are a teacher writing reading material for a tiny language model that learns English one character at a time.',
    `Write about ${chars} characters of ORIGINAL prose in the same style, vocabulary and rhythm as the excerpt below.`,
    'Do not copy the excerpt or quote the book; continue in its spirit with new sentences.',
    'Plain text only: no headings, no lists, no markdown, no web links, no commentary about the task.',
    '',
    'Excerpt:',
    excerpt,
  ].join('\n');
}

// Teacher protocols. "chat": the widely supported chat-completions shape (local model servers
// and most hosted APIs). "messages": the messages shape used by some hosted APIs.
export async function askTeacher({ protocol = 'chat', base, model, key, prompt, headers: extra = {}, maxTokens = 2500, fetchImpl = fetch }) {
  if (!base || !model) throw new Error('a teacher needs --base and --model');
  const url = base.replace(/\/+$/, '');
  if (protocol === 'chat') {
    const headers = { 'content-type': 'application/json', ...extra };
    if (key) headers.authorization = `Bearer ${key}`;
    const res = await fetchImpl(`${url}/chat/completions`, { method: 'POST', headers, body: JSON.stringify({ model, messages: [{ role: 'user', content: prompt }], max_tokens: maxTokens, temperature: 0.8 }) });
    if (!res.ok) throw new Error(`teacher answered ${res.status}`);
    const j = await res.json();
    return j?.choices?.[0]?.message?.content ?? '';
  }
  if (protocol === 'messages') {
    // some providers also require a version header: pass it with --header "name: value"
    const headers = { 'content-type': 'application/json', ...extra };
    if (key) headers['x-api-key'] = key;
    const res = await fetchImpl(`${url}/messages`, { method: 'POST', headers, body: JSON.stringify({ model, max_tokens: maxTokens, messages: [{ role: 'user', content: prompt }] }) });
    if (!res.ok) throw new Error(`teacher answered ${res.status}`);
    const j = await res.json();
    return (j?.content || []).filter((c) => c.type === 'text').map((c) => c.text).join('\n');
  }
  throw new Error(`unknown protocol ${protocol} (use chat or messages)`);
}

// An anonymous random key kept on this machine, like the browser's.
export function contributorKey(dir = path.join(os.homedir(), '.config', 'octophin')) {
  const file = path.join(dir, 'key');
  try {
    const k = fs.readFileSync(file, 'utf8').trim();
    if (/^[0-9a-f]{32}$/.test(k)) return k;
  } catch { /* first run */ }
  const k = crypto.randomBytes(16).toString('hex');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(file, `${k}\n`, { mode: 0o600 });
  return k;
}

export async function status(relay = DEFAULT_RELAY, fetchImpl = fetch) {
  const res = await fetchImpl(`${relay.replace(/\/+$/, '')}/api/status`);
  if (!res.ok) throw new Error(`relay answered ${res.status}`);
  return res.json();
}

// The whole round: ask the teacher, learn locally, send. Returns a short report.
export async function teach(opts) {
  const { relay = DEFAULT_RELAY, protocol = 'chat', base, model, key, headers = {}, label, persona = '', chars = 6000, seconds = 60, dryRun = false, fetchImpl = fetch, keyDir, log = () => {} } = opts;
  const root = relay.replace(/\/+$/, '');
  const st = await status(root, fetchImpl);
  if (!st.born) throw new Error('the creature is not born yet');
  const s = st.status;
  if (s.paused) log('the creature is paused: your update will wait in the queue until a person resumes it');
  if (!s.feedOpen) throw new Error('feeding is closed (warm-up lesson); teachers start with the first book');
  const [cRes, lRes] = await Promise.all([fetchImpl(`${root}/live/creature.bin`), fetchImpl(`${root}/live/lesson.txt`)]);
  if (!cRes.ok || !lRes.ok) throw new Error('could not download the creature or its lesson');
  const creature = B.deserializeCreature(new Uint8Array(await cRes.arrayBuffer()));
  const lesson = await lRes.text();
  const start = Math.floor(Math.random() * Math.max(1, lesson.length - 1500));
  const excerpt = lesson.slice(start, start + 1500);
  log(`asking the teacher (${protocol}, ${model}) for about ${chars} characters`);
  const text = sanitise(await askTeacher({ protocol, base, model, key, headers, prompt: buildPrompt(excerpt, chars, persona), fetchImpl }));
  if (text.length < 200) throw new Error(`the teacher's lesson is too short after cleaning (${text.length} characters)`);
  log(`lesson: ${text.length} characters; training one arm for ${seconds} s`);
  const out = trainArm(creature, s.awake, s.gen, text, { seconds, lr: 1e-3 });
  const body = { ...out.update, sleeps: s.sleeps, who: contributorKey(keyDir), text, teacher: (label || `${protocol}:${model}`).toLowerCase().replace(/[^a-z0-9:._/-]/g, '-').slice(0, 48) };
  const report = { queuedWhilePaused: !!s.paused, gen: s.gen, lesson: s.stageName, arm: out.update.arm, steps: out.steps, bpc: +out.bpc.toFixed(3), chars: text.length, teacher: body.teacher };
  if (dryRun) return { ...report, sent: false };
  const res = await fetchImpl(`${root}/api/update`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  return { ...report, sent: true, relay: `${res.status} ${await res.text()}` };
}
