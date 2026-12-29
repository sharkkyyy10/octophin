// gpu.js — drive the GPU worker (gpu/worker.py) from JavaScript. The worker holds the creature's
// weights on the graphics card, trains on batches of windows and answers greedily; everything
// else (tasks, scoring, decisions) stays here. Set OCTOPHIN_PY to a Python with PyTorch.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import * as B from './brain.js';
import { writeFloats } from './save.js';

const ANSWER_CHUNK = 128;

const WORKER = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'gpu', 'worker.py');

export class GpuBrain {
  // brain: a JS brain whose weights start the GPU copy
  static async start(brain, { lr = 1e-3, clip = 1.0, python = process.env.OCTOPHIN_PY } = {}) {
    if (!python) throw new Error('set OCTOPHIN_PY to a Python with PyTorch');
    const g = new GpuBrain(brain.cfg, python);
    const tmp = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'octo-gpu-')), 'w.f32');
    writeFloats(tmp, brain.params);
    try { g.info = await g.call({ op: 'init', cfg: brain.cfg, weights: tmp, lr, clip }); } finally { fs.rmSync(path.dirname(tmp), { recursive: true, force: true }); }
    return g;
  }

  // a reader (gpu/worker.py): a small transformer that exists only on the GPU worker
  static async startReader(cfg, { seed = 1, lr = 3e-4, clip = 1.0, weights, python = process.env.OCTOPHIN_PY } = {}) {
    if (!python) throw new Error('set OCTOPHIN_PY to a Python with PyTorch');
    const g = new GpuBrain({ kind: 'reader', ...cfg }, python);
    g.info = await g.call({ op: 'init', cfg: g.cfg, seed, lr, clip, ...(weights ? { weights: path.resolve(weights) } : {}) });
    return g;
  }

  constructor(cfg, python) {
    this.cfg = { ...cfg };
    this.proc = spawn(python, ['-I', WORKER], { stdio: ['pipe', 'pipe', 'inherit'] });
    this.pending = [];
    readline.createInterface({ input: this.proc.stdout }).on('line', (line) => {
      const p = this.pending.shift();
      if (!p) return;
      const msg = JSON.parse(line);
      if (msg.error) p.reject(new Error(`GPU worker: ${msg.error}`)); else p.resolve(msg);
    });
    this.proc.on('exit', (code) => { for (const p of this.pending.splice(0)) p.reject(new Error(`GPU worker exited (${code})`)); });
  }

  call(msg) {
    return new Promise((resolve, reject) => { this.pending.push({ resolve, reject }); this.proc.stdin.write(`${JSON.stringify(msg)}\n`); });
  }

  // one training step: example i predicts tokens[pos[i]] from the n tokens before it
  async train(tokens, positions) {
    const n = this.cfg.n, w = new Uint8Array(positions.length * n), t = new Uint8Array(positions.length);
    positions.forEach((p, i) => { w.set(tokens.subarray(p - n, p), i * n); t[i] = tokens[p]; });
    return (await this.call({ op: 'train', windows: Buffer.from(w).toString('base64'), targets: Buffer.from(t).toString('base64') })).loss;
  }

  // greedy answers to many questions at once, each started from the blank window the tests use
  async answers(questions, maxLen) {
    const n = this.cfg.n;
    const prompts = questions.map((q) => Array.from(B.encode(`${' '.repeat(n)}\n${q}`)));
    const outs = [];
    // in chunks, so a long test never asks the card for more memory than a probe does
    for (let i = 0; i < prompts.length; i += ANSWER_CHUNK) {
      const res = await this.call({ op: 'answer', prompts: prompts.slice(i, i + ANSWER_CHUNK), max: maxLen });
      outs.push(...res.outs);
    }
    return outs.map((ids) => B.decode(ids));
  }

  async save(file) { await this.call({ op: 'save', path: path.resolve(file) }); }
  async stop() { this.proc.stdin.write(`${JSON.stringify({ op: 'quit' })}\n`); this.proc.stdin.end(); }
}
