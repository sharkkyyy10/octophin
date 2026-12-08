// One-time, local-only: downloads the public-domain curriculum from Project Gutenberg
// MIRRORS (never the main site, never from CI), cleans it, and writes data/manifest.json
// with a SHA-256 per lesson. The texts are then committed, so CI never downloads anything.
//
//   node ci/fetch-texts.mjs            (skips lessons whose file already exists)
//   node ci/fetch-texts.mjs --manifest (only rebuild data/manifest.json from existing files)
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { ROOT, SETTINGS, args, log } from './common.mjs';

const DATA = path.join(ROOT, 'data');
const MIRRORS = ['https://gutenberg.pglaf.org', 'https://mirrors.xmission.com/gutenberg'];
const a = args();

export function strip(text) {
  const start = text.search(/\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG[^\n]*\n/i);
  const end = text.search(/\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG/i);
  const body = text.slice(start >= 0 ? text.indexOf('\n', start) + 1 : 0, end >= 0 ? end : text.length);
  return normalise(body);
}

// Map typographic characters to ASCII so the 96-symbol alphabet keeps their meaning.
export function normalise(text) {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/[‘’‚′]/g, "'")
    .replace(/[“”„″]/g, '"')
    .replace(/[–]/g, '-')
    .replace(/[—―]/g, '--')
    .replace(/…/g, '...')
    .replace(/[ \t]/g, ' ')
    .replace(/[^\n\x20-\x7E]/g, ' ')
    .replace(/[ ]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim() + '\n';
}

export function mirrorPaths(id) {
  const s = String(id);
  const dirs = s.length === 1 ? '0' : s.slice(0, -1).split('').join('/');
  return [`/cache/epub/${s}/pg${s}.txt`, `/${dirs}/${s}/${s}-0.txt`, `/${dirs}/${s}/${s}.txt`];
}

async function download(id) {
  const tried = [];
  for (const m of MIRRORS) {
    for (const p of mirrorPaths(id)) {
      const url = m + p;
      tried.push(url);
      try {
        const res = await fetch(url, { headers: { 'User-Agent': 'octophin-curriculum (one-time download, cached in git)' } });
        if (res.ok) {
          const text = await res.text();
          if (/PROJECT GUTENBERG/i.test(text) && text.length > 20000) return { url, text };
        }
      } catch { /* try the next mirror */ }
      await new Promise((r) => setTimeout(r, 2000));
    }
  }
  throw new Error(`could not download ebook ${id}. Tried:\n  ${tried.join('\n  ')}\n` +
    `Download the plain-text UTF-8 file by hand from a mirror listed at https://www.gutenberg.org/MIRRORS.ALL and save it as data/<name>.raw.txt, then rerun.`);
}

function sha256(file) { return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'); }

export async function main() {
  fs.mkdirSync(DATA, { recursive: true });
  const stages = [];
  for (const s of SETTINGS.curriculum) {
    const target = path.join(DATA, s.file);
    if (!a.manifest && !fs.existsSync(target)) {
      if (!s.gutenberg) throw new Error(`missing bundled lesson file data/${s.file}`);
      const raw = path.join(DATA, s.file.replace(/\.txt$/, '.raw.txt'));
      let text;
      if (fs.existsSync(raw)) { text = fs.readFileSync(raw, 'utf8'); log('using hand-downloaded', raw); }
      else { const got = await download(s.gutenberg); text = got.text; log('downloaded', got.url); }
      let body = strip(text);
      if (s.maxChars) body = body.slice(0, s.maxChars);
      fs.writeFileSync(target, body);
      if (fs.existsSync(raw)) fs.rmSync(raw);
    }
    if (!fs.existsSync(target)) throw new Error(`missing data/${s.file}`);
    stages.push({ name: s.name, file: s.file, warmup: !!s.warmup, chars: fs.statSync(target).size, sha256: sha256(target), source: s.gutenberg ? `Project Gutenberg ebook #${s.gutenberg}` : 'original' });
    log('lesson', stages.length - 1, s.name, fs.statSync(target).size, 'bytes');
  }
  fs.writeFileSync(path.join(DATA, 'manifest.json'), JSON.stringify({ stages }, null, 1) + '\n');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
