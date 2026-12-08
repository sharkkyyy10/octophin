// arc.js — Octophin's abstraction toolkit (Phase 5): a small grid DSL, a verifier that checks
// a candidate program on a task's training pairs before answering, and program search with two
// attempts per test input, as in the official ARC rules. Pure JavaScript.
//
// A program is a list of primitive names applied left to right, optionally followed by a
// colour map fitted on the training pairs ("recolour").
import { rng } from '../brain/brain.js';
import { LEARNERS } from './arc-learn.js';

const H = (g) => g.length;
const W = (g) => g[0].length;
const make = (h, w, f) => Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => f(y, x)));
export const same = (a, b) => a.length === b.length && a.every((r, y) => r.length === b[y].length && r.every((v, x) => v === b[y][x]));

function background(g) {
  const c = new Array(10).fill(0);
  for (const r of g) for (const v of r) c[v]++;
  return c.indexOf(Math.max(...c));
}

function bbox(g, bg) {
  let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1;
  g.forEach((r, y) => r.forEach((v, x) => { if (v !== bg) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); x0 = Math.min(x0, x); x1 = Math.max(x1, x); } }));
  return y1 < 0 ? null : { y0, y1, x0, x1 };
}

function objects(g, bg) {
  const seen = make(H(g), W(g), () => false), out = [];
  for (let y = 0; y < H(g); y++) for (let x = 0; x < W(g); x++) {
    if (seen[y][x] || g[y][x] === bg) continue;
    const cells = [], stack = [[y, x]];
    seen[y][x] = true;
    while (stack.length) {
      const [cy, cx] = stack.pop();
      cells.push([cy, cx]);
      for (const [dy, dx] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const ny = cy + dy, nx = cx + dx;
        if (ny >= 0 && nx >= 0 && ny < H(g) && nx < W(g) && !seen[ny][nx] && g[ny][nx] !== bg) { seen[ny][nx] = true; stack.push([ny, nx]); }
      }
    }
    out.push(cells);
  }
  return out;
}

function cropTo(g, cells) {
  const ys = cells.map((c) => c[0]), xs = cells.map((c) => c[1]);
  const y0 = Math.min(...ys), x0 = Math.min(...xs);
  return make(Math.max(...ys) - y0 + 1, Math.max(...xs) - x0 + 1, (y, x) => g[y0 + y][x0 + x]);
}

function gravity(g, dy, dx) {
  const bg = background(g), out = make(H(g), W(g), () => bg);
  if (dx === 0) for (let x = 0; x < W(g); x++) {
    const col = g.map((r) => r[x]).filter((v) => v !== bg);
    col.forEach((v, i) => { out[dy > 0 ? H(g) - col.length + i : i][x] = v; });
  } else for (let y = 0; y < H(g); y++) {
    const row = g[y].filter((v) => v !== bg);
    row.forEach((v, i) => { out[y][dx > 0 ? W(g) - row.length + i : i] = v; });
  }
  return out;
}

function fillEnclosed(g) {
  const bg = background(g), h = H(g), w = W(g);
  const vis = make(h, w, () => false), stack = [];
  const push = (y, x) => {
    if (y >= 0 && x >= 0 && y < h && x < w && !vis[y][x] && g[y][x] === bg) {
      vis[y][x] = true;
      stack.push([y, x]);
    }
  };
  for (let x = 0; x < w; x++) { push(0, x); push(h - 1, x); }
  for (let y = 1; y < h - 1; y++) { push(y, 0); push(y, w - 1); }
  while (stack.length) {
    const [cy, cx] = stack.pop();
    for (const [dy, dx] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) push(cy + dy, cx + dx);
  }
  return make(h, w, (y, x) => (g[y][x] === bg && !vis[y][x] ? 8 : g[y][x]));
}

function splitOp(g, fn) {
  const bg = background(g), h = H(g), w = W(g);
  if (h >= 3 && h % 2 === 1) {
    const sy = h >> 1, c = g[sy][0];
    if (c !== bg && g[sy].every((v) => v === c)) {
      return make(sy, w, (y, x) => (fn(g[y][x] !== bg, g[sy + 1 + y][x] !== bg) ? 8 : bg));
    }
  }
  if (w >= 3 && w % 2 === 1) {
    const sx = w >> 1, c = g[0][sx];
    if (c !== bg && g.every((r) => r[sx] === c)) {
      return make(h, sx, (y, x) => (fn(g[y][x] !== bg, g[y][sx + 1 + x] !== bg) ? 8 : bg));
    }
  }
  return null;
}

function mostCommonObject(g) {
  const objs = objects(g, background(g));
  if (!objs.length) return null;
  const seen = new Map();
  for (const cells of objs) {
    const crop = cropTo(g, cells);
    const key = crop.map((r) => r.join(',')).join(';');
    const entry = seen.get(key);
    if (entry) entry.count++;
    else seen.set(key, { crop, count: 1 });
  }
  let best = null;
  for (const entry of seen.values()) {
    if (!best || entry.count > best.count) best = entry;
  }
  return best.crop;
}

function gravityObjects(g) {
  const bg = background(g), h = H(g), out = g.map((r) => [...r]);
  const objs = objects(g, bg).sort((a, b) => Math.max(...b.map((c) => c[0])) - Math.max(...a.map((c) => c[0])));
  for (const cells of objs) {
    const vals = cells.map(([y, x]) => g[y][x]);
    for (const [y, x] of cells) out[y][x] = bg;
    let dy = 0;
    while (cells.every(([y, x]) => y + dy + 1 < h && out[y + dy + 1][x] === bg)) dy++;
    cells.forEach(([y, x], i) => { out[y + dy][x] = vals[i]; });
  }
  return out;
}

const MAX = 30;
const fits = (g) => g && H(g) >= 1 && W(g) >= 1 && H(g) <= MAX && W(g) <= MAX;

export const PRIMS = {
  rot90: (g) => make(W(g), H(g), (y, x) => g[H(g) - 1 - x][y]),
  rot180: (g) => make(H(g), W(g), (y, x) => g[H(g) - 1 - y][W(g) - 1 - x]),
  rot270: (g) => make(W(g), H(g), (y, x) => g[x][W(g) - 1 - y]),
  flipH: (g) => g.map((r) => [...r].reverse()),
  flipV: (g) => [...g].reverse().map((r) => [...r]),
  transpose: (g) => make(W(g), H(g), (y, x) => g[x][y]),
  crop: (g) => { const b = bbox(g, background(g)); return b ? make(b.y1 - b.y0 + 1, b.x1 - b.x0 + 1, (y, x) => g[b.y0 + y][b.x0 + x]) : null; },
  largest: (g) => { const o = objects(g, background(g)); return o.length ? cropTo(g, o.reduce((a, b) => (b.length > a.length ? b : a))) : null; },
  smallest: (g) => { const o = objects(g, background(g)); return o.length ? cropTo(g, o.reduce((a, b) => (b.length < a.length ? b : a))) : null; },
  tile2: (g) => make(H(g) * 2, W(g) * 2, (y, x) => g[y % H(g)][x % W(g)]),
  tile3: (g) => make(H(g) * 3, W(g) * 3, (y, x) => g[y % H(g)][x % W(g)]),
  mirrorTile: (g) => make(H(g) * 2, W(g) * 2, (y, x) => { const yy = y < H(g) ? y : 2 * H(g) - 1 - y, xx = x < W(g) ? x : 2 * W(g) - 1 - x; return g[yy][xx]; }),
  scale2: (g) => make(H(g) * 2, W(g) * 2, (y, x) => g[y >> 1][x >> 1]),
  scale3: (g) => make(H(g) * 3, W(g) * 3, (y, x) => g[Math.floor(y / 3)][Math.floor(x / 3)]),
  halfTop: (g) => (H(g) >= 2 ? g.slice(0, H(g) >> 1).map((r) => [...r]) : null),
  halfLeft: (g) => (W(g) >= 2 ? g.map((r) => r.slice(0, W(g) >> 1)) : null),
  fallDown: (g) => gravity(g, 1, 0),
  fallUp: (g) => gravity(g, -1, 0),
  fallLeft: (g) => gravity(g, 0, -1),
  fallRight: (g) => gravity(g, 0, 1),
  symmetrizeH: (g) => g.map((r) => r.map((v, x) => (v === background(g) ? r[W(g) - 1 - x] : v))),
  symmetrizeV: (g) => g.map((r, y) => r.map((v, x) => (v === background(g) ? g[H(g) - 1 - y][x] : v))),
  removeSingles: (g) => {
    const bg = background(g), out = g.map((r) => [...r]);
    for (const cells of objects(g, bg)) if (cells.length === 1) out[cells[0][0]][cells[0][1]] = bg;
    return out;
  },
  keepLargestColour: (g) => {
    const bg = background(g), counts = new Array(10).fill(0);
    for (const r of g) for (const v of r) if (v !== bg) counts[v]++;
    const max = Math.max(...counts);
    if (max === 0) return null;
    const keep = counts.indexOf(max);
    return g.map((r) => r.map((v) => (v === keep ? v : bg)));
  },
  fillEnclosed,
  outline: (g) => {
    const bg = background(g), h = H(g), w = W(g);
    const adj = (y, x) => [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([dy, dx]) => {
      const ny = y + dy, nx = x + dx;
      return ny >= 0 && nx >= 0 && ny < h && nx < w && g[ny][nx] !== bg;
    });
    return make(h, w, (y, x) => (g[y][x] === bg && adj(y, x) ? 8 : g[y][x]));
  },
  dedupeRows: (g) => g.filter((r, y) => y === 0 || r.some((v, x) => v !== g[y - 1][x])).map((r) => [...r]),
  dedupeCols: (g) => {
    const cols = Array.from({ length: W(g) }, (_, x) => x).filter((x) => x === 0 || g.some((r) => r[x] !== r[x - 1]));
    return g.map((r) => cols.map((x) => r[x]));
  },
  mirrorRight: (g) => make(H(g), W(g) * 2, (y, x) => g[y][x < W(g) ? x : 2 * W(g) - 1 - x]),
  mirrorDown: (g) => make(H(g) * 2, W(g), (y, x) => g[y < H(g) ? y : 2 * H(g) - 1 - y][x]),
  splitAnd: (g) => splitOp(g, (a, b) => a && b),
  splitOr: (g) => splitOp(g, (a, b) => a || b),
  splitXor: (g) => splitOp(g, (a, b) => a !== b),
  mostCommonObject,
  gravityObjects,
  colourCount: (g) => {
    const bg = background(g), seen = new Set(), out = [];
    for (const r of g) for (const v of r) if (v !== bg && !seen.has(v)) { seen.add(v); out.push(v); }
    return out.length ? [out] : null;
  },
};
export const NAMES = Object.keys(PRIMS);
// Learners infer a rule from the task's own training pairs; in a program they are written '@name'
// and may follow one primitive (the learner then sees the primitive's output).
export const LEARNER_NAMES = Object.keys(LEARNERS).map((n) => `@${n}`);

export function apply(program, grid) {
  let g = grid;
  for (const p of program) { g = PRIMS[p](g); if (!fits(g)) return null; }
  return g;
}

// A consistent colour map from program outputs to targets, or null.
export function fitColours(outs, targets) {
  const map = new Array(10).fill(-1);
  for (let i = 0; i < outs.length; i++) {
    const o = outs[i], t = targets[i];
    if (!o || H(o) !== H(t) || W(o) !== W(t)) return null;
    for (let y = 0; y < H(t); y++) for (let x = 0; x < W(t); x++) {
      const a = o[y][x], b = t[y][x];
      if (map[a] === -1) map[a] = b; else if (map[a] !== b) return null;
    }
  }
  return map;
}
const recolour = (g, map) => g.map((r) => r.map((v) => (map[v] === -1 ? v : map[v])));

// Does `program` (with an optional fitted colour map) explain every training pair?
function verifyLearned(program, task) {
  const prefix = program.slice(0, -1), learner = LEARNERS[program[program.length - 1].slice(1)];
  if (!learner) return null;
  const tx = (g) => (prefix.length ? apply(prefix, g) : g);
  const train = task.train.map((p) => ({ input: tx(p.input), output: p.output }));
  const test = task.test.map((t) => ({ input: tx(t.input) }));
  if (train.some((p) => !p.input) || test.some((t) => !t.input)) return null;
  const learned = learner({ train, test });
  if (!learned) return null;
  if (!train.every((p) => { const o = learned.fn(p.input); return o && fits(o) && same(o, p.output); })) return null;
  return { program, map: null, learned: learned.fn, rule: learned.name, prefix };
}

export function verify(program, task) {
  if (program.length && program[program.length - 1].startsWith('@')) return verifyLearned(program, task);
  const outs = task.train.map((p) => apply(program, p.input));
  if (outs.some((o) => !o)) return null;
  if (outs.every((o, i) => same(o, task.train[i].output))) return { program, map: null };
  const map = fitColours(outs, task.train.map((p) => p.output));
  return map ? { program, map } : null;
}

export function answer(found, input) {
  if (found.learned) {
    const g = found.prefix.length ? apply(found.prefix, input) : input;
    const o = g ? found.learned(g) : null;
    return o && fits(o) ? o : null;
  }
  const g = apply(found.program, input);
  return g && found.map ? recolour(g, found.map) : g;
}

export function shapeClass(task) {
  const p = task.train[0];
  const a = H(p.input) * W(p.input), b = H(p.output) * W(p.output);
  return a === b ? 'same' : b < a ? 'smaller' : 'larger';
}

// Every program up to `depth` primitives, shortest first.
export function enumerate(depth = 2) {
  const out = [...LEARNER_NAMES.map((n) => [n]), ...NAMES.map((n) => [n])];
  if (depth >= 2) {
    // voting already refits every learner in 8 orientations; after a primitive it is too costly
    // the costly learners (voting, combining, the per-task model) are never chained after a primitive
    const HEAVY = new Set(['@vote', '@compose', '@model']);
    for (const a of NAMES) for (const l of LEARNER_NAMES) if (!HEAVY.has(l)) out.push([a, l]);
    for (const a of NAMES) for (const b of NAMES) out.push([a, b]);
  }
  return out;
}

// Search: try candidates in order, keep the first two that pass the verifier (distinct
// answers), stop at `budget` candidate checks. Returns the attempts and the checks used.
export function search(task, order, budget) {
  const found = [];
  let checks = 0;
  for (const program of order) {
    if (checks >= budget || found.length >= 2) break;
    checks++;
    const v = verify(program, task);
    if (!v) continue;
    const preds = task.test.map((t) => answer(v, t.input));
    if (found.some((f) => f.preds.every((p, i) => p && preds[i] && same(p, preds[i])))) continue;
    found.push({ ...v, preds });
  }
  return { found, checks };
}

// Official-style score for one task: the share of test outputs matched by either attempt.
export function score(task, found) {
  let ok = 0;
  task.test.forEach((t, i) => { if (found.some((f) => f.preds[i] && same(f.preds[i], t.output))) ok++; });
  return ok / task.test.length;
}

// Uniform control: every program in a seeded random order.
export function uniformOrder(seed, depth = 2) {
  const all = enumerate(depth), r = rng(seed);
  for (let i = all.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [all[i], all[j]] = [all[j], all[i]]; }
  return all;
}

// The arms' proposals: a prior over primitives per shape class, learned from programs that
// solved training tasks; candidates are ordered by the product of their primitives' priors.
export class ProposalPrior {
  constructor() { this.counts = { same: {}, smaller: {}, larger: {} }; this.solved = 0; }
  learn(task, program) {
    const c = this.counts[shapeClass(task)];
    for (const p of program) c[p] = (c[p] || 0) + 1;
    this.solved++;
  }
  order(task, depth = 2) {
    const c = this.counts[shapeClass(task)];
    const total = Object.values(c).reduce((a, b) => a + b, 0) + NAMES.length + LEARNER_NAMES.length;
    const lp = (n) => Math.log(((c[n] || 0) + 1) / total);
    return enumerate(depth).map((prog) => ({ prog, s: prog.reduce((t, n) => t + lp(n), 0) })).sort((a, b) => b.s - a.s).map((x) => x.prog);
  }
}
