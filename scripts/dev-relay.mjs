// Runs the edge worker locally on 127.0.0.1 with a SQLite-backed D1 and a tiny static
// site, for development and for attack testing. It never listens on a public address.
//   node scripts/dev-relay.mjs [--port 8787] [--token <relay token>]
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import worker from '../worker/index.js';
import { createD1 } from '../tests/helpers/d1.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const port = Number(opt('port', 8787));
const env = {
  DB: createD1(path.join(ROOT, 'worker/schema.sql')),
  RELAY_TOKEN: opt('token', 'local-relay-token-0123456789abcdef0123'),
  ASSETS: { fetch: async () => new Response('<!doctype html><title>Octophin (local)</title>', { headers: { 'content-type': 'text/html' } }) },
};

http.createServer(async (req, res) => {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const init = { method: req.method, headers: { ...req.headers, 'cf-connecting-ip': req.headers['x-test-ip'] || req.socket.remoteAddress } };
  if (!['GET', 'HEAD'].includes(req.method)) init.body = Buffer.concat(chunks);
  try {
    const r = await worker.fetch(new Request(`http://127.0.0.1:${port}${req.url}`, init), env);
    res.writeHead(r.status, Object.fromEntries(r.headers));
    res.end(Buffer.from(await r.arrayBuffer()));
  } catch (e) {
    res.writeHead(500, { 'content-type': 'text/plain' });
    res.end(`worker crashed: ${e.message}`);
  }
}).listen(port, '127.0.0.1', () => console.log(`local relay on http://127.0.0.1:${port}`));
