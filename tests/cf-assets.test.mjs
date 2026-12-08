// The deploy helper: _headers and _redirects are sent as asset rules in the metadata, never
// uploaded as public files (the first live deploy served _headers as a page and ignored it).
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const helper = path.join(ROOT, 'scripts/cf-assets.mjs');

test('header rules travel in the metadata, not as an asset', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'octophin-assets-'));
  const site = path.join(dir, 'site'), work = path.join(dir, 'work');
  fs.mkdirSync(site);
  fs.writeFileSync(path.join(site, 'index.html'), '<title>Octophin</title>');
  fs.writeFileSync(path.join(site, '_headers'), "/*\n  Content-Security-Policy: frame-ancestors 'none'\n");
  const count = execFileSync(process.execPath, [helper, 'manifest', site, work], { encoding: 'utf8' }).trim();
  assert.equal(count, '1');
  const manifest = JSON.parse(fs.readFileSync(path.join(work, 'manifest-body.json'), 'utf8')).manifest;
  assert.deepEqual(Object.keys(manifest), ['/index.html']);
  const out = path.join(work, 'meta.json');
  execFileSync(process.execPath, [helper, 'metadata', 'jwt', '2026-11-01', out, 'db-uuid'], { env: { ...process.env, CF_ASSET_DIR: site } });
  const meta = JSON.parse(fs.readFileSync(out, 'utf8'));
  assert.match(meta.assets.config._headers, /frame-ancestors 'none'/);
  assert.equal(meta.assets.config._redirects, undefined);
  assert.deepEqual(meta.bindings.map((b) => b.name), ['ASSETS', 'DB']);
  execFileSync(process.execPath, [helper, 'metadata', 'jwt', '2026-11-01', out], { env: { ...process.env, CF_ASSET_DIR: '' } });
  assert.equal(JSON.parse(fs.readFileSync(out, 'utf8')).assets.config._headers, undefined);
});
