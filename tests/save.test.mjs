import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { writeFloats } from '../brain/save.js';

test('weights written in small pieces read back exactly', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'octo-save-'));
  const w = new Float32Array(1001).map((_, i) => Math.sin(i) * 1e3);
  for (const piece of [4, 12, 1000, 1 << 28]) {
    const f = path.join(dir, `w${piece}.f32`);
    writeFloats(f, w, piece);
    const raw = fs.readFileSync(f);
    assert.deepEqual(new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4), w);
  }
  fs.rmSync(dir, { recursive: true });
});

test('a view into a larger array writes only its own weights', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'octo-save-'));
  const all = new Float32Array(100).map((_, i) => i), view = all.subarray(10, 30), f = path.join(dir, 'v.f32');
  writeFloats(f, view, 8);
  const raw = fs.readFileSync(f);
  assert.deepEqual(new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4), view);
  fs.rmSync(dir, { recursive: true });
});
