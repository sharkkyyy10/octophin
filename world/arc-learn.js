// arc-learn.js — learners for Octophin's abstraction toolkit (Phase 5). A learner looks only at
// one task's training pairs, infers a rule, and returns a function for the test input, or null
// when no rule of its kind explains every training pair. They never see any other task.
// Pure JavaScript.
import { learnModel } from './arc-model.js';

const H = (g) => g.length;
const W = (g) => g[0].length;
const make = (h, w, f) => Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => f(y, x)));
const same = (a, b) => a.length === b.length && a.every((r, y) => r.length === b[y].length && r.every((v, x) => v === b[y][x]));
const sameShape = (a, b) => H(a) === H(b) && W(a) === W(b);

function counts(g) {
  const c = new Array(10).fill(0);
  for (const r of g) for (const v of r) c[v]++;
  return c;
}
function background(g) {
  const c = counts(g);
  return c.indexOf(Math.max(...c));
}

// ---------------------------------------------------------------- local rules
// Output cell = f(features of the input around it). Feature sets go from general to specific;
// the first that is consistent on every training pair and covers every test cell wins.
const at = (g, y, x) => (y >= 0 && x >= 0 && y < H(g) && x < W(g) ? g[y][x] : -1);
const N4 = [[-1, 0], [0, 1], [1, 0], [0, -1]];
const N8 = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
// Object context of every cell (cached per grid): the 4-connected same-colour component it
// belongs to, its size and size rank, whether it touches the border, and for background cells
// whether they are enclosed (not connected to the border).
const ctxCache = new WeakMap();
function context(g) {
  if (ctxCache.has(g)) return ctxCache.get(g);
  const h = H(g), w = W(g), bg = background(g);
  const comp = make(h, w, () => -1), info = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (comp[y][x] >= 0) continue;
    const id = info.length, c = g[y][x], stack = [[y, x]];
    let size = 0, border = false, cells = [];
    comp[y][x] = id;
    while (stack.length) {
      const [cy, cx] = stack.pop();
      size++; cells.push([cy, cx]);
      if (cy === 0 || cx === 0 || cy === h - 1 || cx === w - 1) border = true;
      for (const [dy, dx] of N4) {
        const ny = cy + dy, nx = cx + dx;
        if (ny >= 0 && nx >= 0 && ny < h && nx < w && comp[ny][nx] < 0 && g[ny][nx] === c) { comp[ny][nx] = id; stack.push([ny, nx]); }
      }
    }
    const ys = cells.map((q) => q[0]), xs = cells.map((q) => q[1]);
    info.push({ c, size, border, hh: Math.max(...ys) - Math.min(...ys) + 1, ww: Math.max(...xs) - Math.min(...xs) + 1 });
  }
  const fg = info.filter((o) => o.c !== bg).map((o) => o.size);
  const sizes = [...new Set(fg)].sort((a, b) => b - a);
  const out = { comp, info, bg, rank: (o) => (o.c === bg ? -1 : sizes.indexOf(o.size)), nSizes: sizes.length };
  ctxCache.set(g, out);
  return out;
}
const obj = (g, y, x) => { const k = context(g); return k.info[k.comp[y][x]]; };

const FEATURES = {
  colour: (g, y, x) => `${g[y][x]}`,
  colourRowCol: (g, y, x) => `${g[y][x]}|${[...new Set(g[y])].sort().join('')}|${[...new Set(g.map((r) => r[x]))].sort().join('')}`,
  colourEnclosed: (g, y, x) => { const o = obj(g, y, x); return `${g[y][x]}|${o.border ? 'open' : 'closed'}`; },
  colourSize: (g, y, x) => `${g[y][x]}|${obj(g, y, x).size}`,
  colourRank: (g, y, x) => { const k = context(g), o = obj(g, y, x), r = k.rank(o); return `${g[y][x]}|${r === 0 ? 'largest' : r === k.nSizes - 1 ? 'smallest' : r < 0 ? 'bg' : 'mid'}`; },
  colourShape: (g, y, x) => { const o = obj(g, y, x); return `${g[y][x]}|${o.hh}x${o.ww}|${o.size}`; },
  colourN4: (g, y, x) => `${g[y][x]}|${N4.map(([dy, dx]) => at(g, y + dy, x + dx)).join(',')}`,
  colourN8count: (g, y, x) => { const bg = background(g); return `${g[y][x]}|${N8.filter(([dy, dx]) => { const v = at(g, y + dy, x + dx); return v >= 0 && v !== bg; }).length}`; },
  colourN8: (g, y, x) => `${g[y][x]}|${N8.map(([dy, dx]) => at(g, y + dy, x + dx)).join(',')}`,
  colourRays: (g, y, x) => {
    // the first non-background colour seen in each of the four directions
    const bg = background(g);
    return `${g[y][x]}|${N4.map(([dy, dx]) => { let yy = y + dy, xx = x + dx; while (at(g, yy, xx) === bg) { yy += dy; xx += dx; } return at(g, yy, xx); }).join(',')}`;
  },
};

export function learnLocal(task) {
  if (!task.train.every((p) => sameShape(p.input, p.output))) return null;
  for (const [name, f] of Object.entries(FEATURES)) {
    const table = new Map();
    let ok = true;
    for (const p of task.train) {
      for (let y = 0; y < H(p.input) && ok; y++) for (let x = 0; x < W(p.input); x++) {
        const k = f(p.input, y, x), v = p.output[y][x];
        if (table.has(k) && table.get(k) !== v) { ok = false; break; }
        table.set(k, v);
      }
    }
    if (!ok) continue;
    // the rule must actually change something, or it is just the identity
    if (task.train.every((p) => same(p.input, p.output))) return null;
    const fn = (g) => {
      const out = make(H(g), W(g), (y, x) => table.get(f(g, y, x)));
      return out.every((r) => r.every((v) => v !== undefined)) ? out : null;
    };
    if (task.test.every((t) => fn(t.input))) return { name: `local:${name}`, fn };
  }
  return null;
}

// ---------------------------------------------------------------- completion
// A mask colour hides part of a grid that is symmetric or periodic; rebuild the hidden cells.
function maskColour(task) {
  // a colour present in every input and absent from every output of the same shape
  for (let c = 0; c < 10; c++) {
    if (task.train.every((p) => p.input.some((r) => r.includes(c)) && !p.output.some((r) => r.includes(c)))) return c;
  }
  return null;
}

const SYMS = [
  (y, x, h, w, ay, ax) => [ay - y, x], // mirror top-bottom about axis ay (= h - 1 when centred)
  (y, x, h, w, ay, ax) => [y, ax - x], // mirror left-right
  (y, x, h, w, ay, ax) => [ay - y, ax - x], // rotate 180
  (y, x) => [x, y], // transpose
  (y, x, h, w, ay, ax) => [ax - x, ay - y], // anti-transpose
];

function symmetryFill(g, mask) {
  const h = H(g), w = W(g);
  const out = g.map((r) => [...r]);
  // try every symmetry with every axis position; keep those consistent on all known cells
  const good = [];
  for (let s = 0; s < SYMS.length; s++) {
    for (let ay = h - 4; ay <= h + 2; ay++) for (let ax = w - 4; ax <= w + 2; ax++) {
      let agree = 0, clash = 0;
      for (let y = 0; y < h && clash === 0; y++) for (let x = 0; x < w; x++) {
        const [yy, xx] = SYMS[s](y, x, h, w, ay, ax);
        const a = g[y][x], b = at(g, yy, xx);
        if (a === mask || b === mask || b < 0) continue;
        if (a === b) agree++; else { clash++; break; }
      }
      if (clash === 0 && agree > (h * w) / 4) good.push([s, ay, ax]);
      if (s >= 3) break; // transposes do not use the axes
    }
  }
  if (!good.length) return null;
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (out[y][x] !== mask) continue;
      for (const [s, ay, ax] of good) {
        const [yy, xx] = SYMS[s](y, x, h, w, ay, ax);
        const v = at(out, yy, xx);
        if (v >= 0 && v !== mask) { out[y][x] = v; break; }
      }
    }
  }
  return out.some((r) => r.includes(mask)) ? null : out;
}

function periodicFill(g, mask) {
  const h = H(g), w = W(g);
  for (let area = 1; area <= h * w; area++) {
    for (let py = 1; py <= h; py++) {
      if (area % py) continue;
      const px = area / py;
      if (px > w) continue;
      const tile = make(py, px, () => -1);
      let ok = true;
      for (let y = 0; y < h && ok; y++) for (let x = 0; x < w; x++) {
        const v = g[y][x];
        if (v === mask) continue;
        const t = tile[y % py][x % px];
        if (t === -1) tile[y % py][x % px] = v; else if (t !== v) { ok = false; break; }
      }
      if (!ok || (py === h && px === w)) continue;
      if (tile.some((r) => r.includes(-1))) continue;
      return make(h, w, (y, x) => tile[y % py][x % px]);
    }
  }
  return null;
}

function maskBox(g, mask) {
  let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1;
  g.forEach((r, y) => r.forEach((v, x) => { if (v === mask) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); x0 = Math.min(x0, x); x1 = Math.max(x1, x); } }));
  return y1 < 0 ? null : { y0, y1, x0, x1 };
}

export function learnCompletion(task) {
  const mask = maskColour(task);
  if (mask === null) return null;
  const fills = [['symmetry', symmetryFill], ['period', periodicFill]];
  for (const [name, fill] of fills) {
    // whole grid repaired, or only the masked box returned
    for (const crop of [false, true]) {
      const fn = (g) => {
        const full = fill(g, mask);
        if (!full) return null;
        if (!crop) return full;
        const b = maskBox(g, mask);
        return b ? make(b.y1 - b.y0 + 1, b.x1 - b.x0 + 1, (y, x) => full[b.y0 + y][b.x0 + x]) : null;
      };
      if (task.train.every((p) => { const o = fn(p.input); return o && same(o, p.output); })) return { name: `complete:${name}${crop ? ':crop' : ''}`, fn };
    }
  }
  return null;
}

// ---------------------------------------------------------------- crop by rule
function objects(g, bg, diag) {
  const seen = make(H(g), W(g), () => false), out = [];
  const nb = diag ? N8 : N4;
  for (let y = 0; y < H(g); y++) for (let x = 0; x < W(g); x++) {
    if (seen[y][x] || g[y][x] === bg) continue;
    const cells = [], stack = [[y, x]];
    seen[y][x] = true;
    while (stack.length) {
      const [cy, cx] = stack.pop();
      cells.push([cy, cx]);
      for (const [dy, dx] of nb) {
        const ny = cy + dy, nx = cx + dx;
        if (ny >= 0 && nx >= 0 && ny < H(g) && nx < W(g) && !seen[ny][nx] && g[ny][nx] !== bg) { seen[ny][nx] = true; stack.push([ny, nx]); }
      }
    }
    const ys = cells.map((c) => c[0]), xs = cells.map((c) => c[1]);
    const box = { y0: Math.min(...ys), y1: Math.max(...ys), x0: Math.min(...xs), x1: Math.max(...xs) };
    const crop = make(box.y1 - box.y0 + 1, box.x1 - box.x0 + 1, (yy, xx) => g[box.y0 + yy][box.x0 + xx]);
    const colours = new Set(cells.map(([cy, cx]) => g[cy][cx]));
    out.push({ cells, box, crop, colours, size: cells.length, area: crop.length * crop[0].length });
  }
  return out;
}

const PICKS = {
  largest: (os) => os.reduce((a, b) => (b.size > a.size ? b : a)),
  smallest: (os) => os.reduce((a, b) => (b.size < a.size ? b : a)),
  mostColours: (os) => os.reduce((a, b) => (b.colours.size > a.colours.size ? b : a)),
  uniqueColour: (os) => { const key = (o) => [...o.colours].sort().join(); const c = new Map(); for (const o of os) c.set(key(o), (c.get(key(o)) || 0) + 1); const u = os.filter((o) => c.get(key(o)) === 1); return u.length === 1 ? u[0] : null; },
  uniqueShape: (os) => { const key = (o) => o.crop.map((r) => r.map((v) => (v ? 1 : 0)).join('')).join('/'); const c = new Map(); for (const o of os) c.set(key(o), (c.get(key(o)) || 0) + 1); const u = os.filter((o) => c.get(key(o)) === 1); return u.length === 1 ? u[0] : null; },
  densest: (os) => os.reduce((a, b) => (b.size / b.area > a.size / a.area ? b : a)),
  sparsest: (os) => os.reduce((a, b) => (b.size / b.area < a.size / a.area ? b : a)),
  topmost: (os) => os.reduce((a, b) => (b.box.y0 < a.box.y0 ? b : a)),
  bottommost: (os) => os.reduce((a, b) => (b.box.y1 > a.box.y1 ? b : a)),
  symmetric: (os) => { const s = os.filter((o) => same(o.crop, o.crop.map((r) => [...r].reverse())) || same(o.crop, [...o.crop].reverse())); return s.length === 1 ? s[0] : null; },
  asymmetric: (os) => { const s = os.filter((o) => !(same(o.crop, o.crop.map((r) => [...r].reverse())) || same(o.crop, [...o.crop].reverse()))); return s.length === 1 ? s[0] : null; },
};

// Crops that are not single objects: the box around one colour, or the inside of a frame.
function colourBox(g, c) {
  let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1;
  g.forEach((r, y) => r.forEach((v, x) => { if (v === c) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); x0 = Math.min(x0, x); x1 = Math.max(x1, x); } }));
  return y1 < 0 ? null : { y0, y1, x0, x1 };
}
const cut = (g, b, inset) => (b.y1 - b.y0 + 1 - 2 * inset >= 1 && b.x1 - b.x0 + 1 - 2 * inset >= 1
  ? make(b.y1 - b.y0 + 1 - 2 * inset, b.x1 - b.x0 + 1 - 2 * inset, (y, x) => g[b.y0 + inset + y][b.x0 + inset + x]) : null);

export function learnCrop(task) {
  if (task.train.every((p) => sameShape(p.input, p.output))) return null;
  // the box around (or inside) the cells of one colour, the same colour in every pair
  for (let c = 0; c < 10; c++) for (const inset of [0, 1]) {
    const fn = (g) => { const b = colourBox(g, c); return b ? cut(g, b, inset) : null; };
    if (task.train.every((p) => { const o = fn(p.input); return o && same(o, p.output); })) return { name: `crop:colourBox${inset ? ':inside' : ''}`, fn };
  }
  for (const diag of [false, true]) for (const [name, pick] of Object.entries(PICKS)) {
    const fn = (g) => {
      const os = objects(g, background(g), diag);
      if (os.length < 2) return null;
      const o = pick(os);
      return o ? o.crop : null;
    };
    if (task.train.every((p) => { const o = fn(p.input); return o && same(o, p.output); })) return { name: `crop:${name}${diag ? ':8' : ''}`, fn };
  }
  return null;
}

// ---------------------------------------------------------------- split and combine
// Separator lines of one colour cut the grid into equal parts; each output cell is a lookup on
// the parts' cells at that position (on/off pattern -> colour), learned from the pairs.
function splitParts(g) {
  const h = H(g), w = W(g), bg = background(g);
  const fullRow = (y) => g[y].every((v) => v === g[y][0]) && g[y][0] !== bg;
  const fullCol = (x) => g.every((r) => r[x] === g[0][x]) && g[0][x] !== bg;
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) if (fullRow(y)) rows.push(y);
  for (let x = 0; x < w; x++) if (fullCol(x)) cols.push(x);
  const cuts = (n, lines) => { const out = []; let s = 0; for (const l of [...lines, n]) { if (l > s) out.push([s, l]); s = l + 1; } return out; };
  const ry = cuts(h, rows), rx = cuts(w, cols);
  if (ry.length * rx.length < 2) return null;
  const parts = [];
  for (const [y0, y1] of ry) for (const [x0, x1] of rx) parts.push(make(y1 - y0, x1 - x0, (y, x) => g[y0 + y][x0 + x]));
  if (!parts.every((p) => sameShape(p, parts[0]))) return null;
  return { parts, bg };
}

export function learnSplit(task) {
  const table = new Map();
  for (const p of task.train) {
    const s = splitParts(p.input);
    if (!s || !sameShape(s.parts[0], p.output)) return null;
    for (let y = 0; y < H(p.output); y++) for (let x = 0; x < W(p.output); x++) {
      const k = s.parts.map((q) => (q[y][x] === s.bg ? 0 : 1)).join('');
      if (table.has(k) && table.get(k) !== p.output[y][x]) return null;
      table.set(k, p.output[y][x]);
    }
  }
  const fn = (g) => {
    const s = splitParts(g);
    if (!s) return null;
    const out = make(H(s.parts[0]), W(s.parts[0]), (y, x) => table.get(s.parts.map((q) => (q[y][x] === s.bg ? 0 : 1)).join('')));
    return out.every((r) => r.every((v) => v !== undefined)) ? out : null;
  };
  return task.test.every((t) => fn(t.input)) ? { name: 'split:table', fn } : null;
}

// ---------------------------------------------------------------- scaling
// Output is the input scaled by a factor read off the pairs (block or tile), possibly with a
// learned colour change.
export function learnScale(task) {
  const r = task.train.map((p) => [H(p.output) / H(p.input), W(p.output) / W(p.input)]);
  const [fy, fx] = r[0];
  if (!r.every(([a, b]) => a === fy && b === fx) || !Number.isInteger(fy) || !Number.isInteger(fx) || fy * fx < 2) return null;
  const modes = {
    block: (g) => make(H(g) * fy, W(g) * fx, (y, x) => g[Math.floor(y / fy)][Math.floor(x / fx)]),
    tile: (g) => make(H(g) * fy, W(g) * fx, (y, x) => g[y % H(g)][x % W(g)]),
    selfSimilar: (g) => { const bg = background(g); return fy === H(g) && fx === W(g) ? make(H(g) * fy, W(g) * fx, (y, x) => (g[Math.floor(y / H(g))][Math.floor(x / W(g))] !== bg ? g[y % H(g)][x % W(g)] : bg)) : null; },
  };
  for (const [name, f] of Object.entries(modes)) {
    if (task.train.every((p) => { const o = f(p.input); return o && same(o, p.output); })) return { name: `scale:${name}`, fn: f };
  }
  return null;
}

export const LEARNERS = { local: learnLocal, completion: learnCompletion, crop: learnCrop, split: learnSplit, scale: learnScale };

// ---------------------------------------------------------------- decision trees
// Each output cell is predicted by a small decision tree over many features of the input cell.
// A leaf either names a colour or copies one of the features (for example "the colour of my
// mirror partner"). The tree must fit every training cell exactly with at most MAX_LEAVES
// leaves, so it cannot just memorise; the smallest explanation is kept.
const MAX_LEAVES = 12; // chosen on the training set: 3, 5, 8, 12 leaves gave 112, 118.5, 123, 125 correct
const NUMERIC = new Set();
function cellFeatures(g) {
  const h = H(g), w = W(g), k = context(g), bg = k.bg;
  const c = counts(g), order = [...c.keys()].sort((a, b) => c[b] - c[a]);
  const rowCount = g.map((r) => r.filter((v) => v !== bg).length);
  const colCount = Array.from({ length: w }, (_, x) => g.filter((r) => r[x] !== bg).length);
  const ray = (y, x, dy, dx) => { let yy = y + dy, xx = x + dx; while (at(g, yy, xx) === bg) { yy += dy; xx += dx; } return at(g, yy, xx); };
  const rows = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const o = k.info[k.comp[y][x]], r = k.rank(o);
    const f = [
      g[y][x], ...N8.map(([dy, dx]) => at(g, y + dy, x + dx)),
      y, x, h - 1 - y, w - 1 - x, y % 2, x % 2, y % 3, x % 3,
      o.size, o.border ? 1 : 0, r, o.hh, o.ww,
      rowCount[y], colCount[x],
      ray(y, x, -1, 0), ray(y, x, 0, 1), ray(y, x, 1, 0), ray(y, x, 0, -1),
      g[y][w - 1 - x], g[h - 1 - y][x], g[h - 1 - y][w - 1 - x], h === w ? g[x][y] : -1,
      order.indexOf(g[y][x]), N8.filter(([dy, dx]) => at(g, y + dy, x + dx) === g[y][x]).length,
      Math.min(y, x, h - 1 - y, w - 1 - x),
    ];
    rows.push(f);
  }
  return rows;
}
// feature indices that are ordered quantities (threshold splits allowed)
for (const i of [9, 10, 11, 12, 17, 19, 20, 21, 22, 23, 33, 34, 35]) NUMERIC.add(i);
const COLOURISH = new Set([0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 25, 26, 27, 28, 29, 30, 31]);

function buildTree(samples, depth, budget) {
  // samples: [{ f, y }]
  const ys = samples.map((s) => s.y);
  if (ys.every((v) => v === ys[0])) return { leaf: true, colour: ys[0] };
  for (const i of COLOURISH) if (samples.every((s) => s.f[i] === s.y)) return { leaf: true, copy: i };
  if (depth === 0 || budget.leaves >= MAX_LEAVES) return null;
  const nf = samples[0].f.length;
  // Prefer a split after which both sides are single leaves (a colour or a copy): such
  // explanations carry over to unseen colours better than greedy colour-by-colour splits.
  const single = (part) => {
    const v0 = part[0].y;
    if (part.every((s) => s.y === v0)) return { leaf: true, colour: v0 };
    for (const j of COLOURISH) if (part.every((s) => s.f[j] === s.y)) return { leaf: true, copy: j };
    return null;
  };
  if (budget.leaves + 1 <= MAX_LEAVES) {
    let pick = null;
    for (let i = 0; i < nf && !pick; i++) {
      const vals = [...new Set(samples.map((s) => s.f[i]))];
      if (vals.length < 2) continue;
      const tests = NUMERIC.has(i) ? vals.map((v) => ['le', v]) : vals.map((v) => ['eq', v]);
      for (const [op, v] of tests) {
        const yes = [], no = [];
        for (const s of samples) ((op === 'eq' ? s.f[i] === v : s.f[i] <= v) ? yes : no).push(s);
        if (!yes.length || !no.length) continue;
        const a = single(yes), b = single(no);
        if (a && b && (a.copy !== undefined || b.copy !== undefined)) { pick = { i, op, v, yes: a, no: b }; break; }
      }
    }
    if (pick) { budget.leaves++; return pick; }
  }
  let best = null;
  const impurity = (part) => { const m = new Map(); for (const s of part) m.set(s.y, (m.get(s.y) || 0) + 1); let e = 0; for (const n of m.values()) { const p = n / part.length; e -= p * Math.log2(p); } return e * part.length; };
  for (let i = 0; i < nf; i++) {
    const vals = [...new Set(samples.map((s) => s.f[i]))];
    if (vals.length < 2) continue;
    const tests = vals.map((v) => ['eq', v]);
    if (NUMERIC.has(i)) for (const v of vals) tests.push(['le', v]);
    for (const [op, v] of tests) {
      const yes = [], no = [];
      for (const s of samples) ((op === 'eq' ? s.f[i] === v : s.f[i] <= v) ? yes : no).push(s);
      if (!yes.length || !no.length) continue;
      const cost = impurity(yes) + impurity(no);
      if (!best || cost < best.cost) best = { cost, i, op, v, yes, no };
    }
  }
  if (!best) return null;
  const left = buildTree(best.yes, depth - 1, budget);
  if (!left) return null;
  budget.leaves++;
  const right = buildTree(best.no, depth - 1, budget);
  if (!right) return null;
  return { i: best.i, op: best.op, v: best.v, yes: left, no: right };
}
function runTree(t, f) {
  while (!t.leaf) t = (t.op === 'eq' ? f[t.i] === t.v : f[t.i] <= t.v) ? t.yes : t.no;
  return t.copy !== undefined ? f[t.copy] : t.colour;
}

export function learnTree(task) {
  if (!task.train.every((p) => sameShape(p.input, p.output))) return null;
  if (task.train.every((p) => same(p.input, p.output))) return null;
  const samples = [];
  for (const p of task.train) {
    const fs = cellFeatures(p.input), w = W(p.input);
    fs.forEach((f, i) => samples.push({ f, y: p.output[Math.floor(i / w)][i % w] }));
  }
  if (samples.length > 6000) return null;
  const budget = { leaves: 1 };
  const tree = buildTree(samples, 6, budget);
  if (!tree) return null;
  const fn = (g) => {
    const fs = cellFeatures(g), w = W(g);
    const out = make(H(g), w, (y, x) => runTree(tree, fs[y * w + x]));
    return out.every((r) => r.every((v) => Number.isInteger(v) && v >= 0 && v <= 9)) ? out : null;
  };
  return task.test.every((t) => fn(t.input)) ? { name: `tree:${budget.leaves}`, fn } : null;
}
LEARNERS.tree = learnTree;

// ---------------------------------------------------------------- augmentation voting
// A real rule does not care how the task is turned: fit every learner on each of the 8
// rotations and reflections of the task, map its answers back, and vote. An answer is offered
// only when at least MIN_VOTES independent fits agree, which filters out rules that merely
// happened to fit the training pairs.
const MIN_VOTES = 2;
const tr = (g) => make(W(g), H(g), (y, x) => g[x][y]);
const fh = (g) => g.map((r) => [...r].reverse());
const fv = (g) => [...g].reverse().map((r) => [...r]);
const D4 = [
  [(g) => g, (g) => g],
  [(g) => fh(tr(g)), (g) => tr(fh(g))], // rotate 90
  [(g) => fh(fv(g)), (g) => fv(fh(g))], // rotate 180
  [(g) => tr(fh(g)), (g) => fh(tr(g))], // rotate 270
  [fh, fh],
  [fv, fv],
  [tr, tr],
  [(g) => fh(fv(tr(g))), (g) => tr(fv(fh(g)))], // anti-transpose
];

export function learnVote(task) {
  const fitted = [];
  for (const [name, learner] of Object.entries(LEARNERS)) {
    if (name === 'vote' || name === 'compose' || name === 'model') continue; // too costly to refit 8 times
    for (const [fwd, back] of D4) {
      const t = { train: task.train.map((p) => ({ input: fwd(p.input), output: fwd(p.output) })), test: task.test.map((q) => ({ input: fwd(q.input) })) };
      const l = learner(t);
      if (l) fitted.push({ fn: (g) => { const o = l.fn(fwd(g)); return o ? back(o) : null; }, name: l.name });
    }
  }
  if (fitted.length < MIN_VOTES) return null;
  const fn = (g) => {
    const votes = new Map();
    for (const f of fitted) {
      const o = f.fn(g);
      if (!o) continue;
      const k = JSON.stringify(o);
      const e = votes.get(k) || { o, n: 0 };
      e.n++;
      votes.set(k, e);
    }
    let best = null;
    for (const e of votes.values()) if (!best || e.n > best.n) best = e;
    return best && best.n >= MIN_VOTES ? best.o : null;
  };
  return task.test.every((q) => fn(q.input)) ? { name: `vote:${fitted.length}`, fn } : null;
}
LEARNERS.vote = learnVote;

// ---------------------------------------------------------------- learners that combine
// Stage one changes the shape (crop by a rule, scale, pick one part of a split grid); stage two
// (a local rule or a decision tree) learns the content. Stage two is fitted only when stage one
// produces exactly the output's shape on every training pair.
function stages(task) {
  const out = [];
  for (const diag of [false, true]) for (const [name, pick] of Object.entries(PICKS)) {
    out.push({ name: `crop:${name}${diag ? ':8' : ''}`, f: (g) => { const os = objects(g, background(g), diag); if (os.length < 2) return null; const o = pick(os); return o ? o.crop : null; } });
  }
  for (let c = 0; c < 10; c++) for (const inset of [0, 1]) out.push({ name: `box:${c}:${inset}`, f: (g) => { const b = colourBox(g, c); return b ? cut(g, b, inset) : null; } });
  const r = task.train.map((p) => [H(p.output) / H(p.input), W(p.output) / W(p.input)]);
  const [fy, fx] = r[0];
  if (r.every(([a, b]) => a === fy && b === fx) && Number.isInteger(fy) && Number.isInteger(fx) && fy * fx > 1 && fy <= 5 && fx <= 5) {
    out.push({ name: 'scale:block', f: (g) => make(H(g) * fy, W(g) * fx, (y, x) => g[Math.floor(y / fy)][Math.floor(x / fx)]) });
    out.push({ name: 'scale:tile', f: (g) => make(H(g) * fy, W(g) * fx, (y, x) => g[y % H(g)][x % W(g)]) });
  }
  for (const k of [0, 1, 2, 3]) out.push({ name: `part:${k}`, f: (g) => { const s = splitParts(g); return s && s.parts[k] ? s.parts[k] : null; } });
  const density = (q, bg) => q.flat().filter((v) => v !== bg).length;
  out.push({ name: 'part:densest', f: (g) => { const s = splitParts(g); return s ? s.parts.reduce((a, b) => (density(b, s.bg) > density(a, s.bg) ? b : a)) : null; } });
  out.push({ name: 'part:sparsest', f: (g) => { const s = splitParts(g); return s ? s.parts.reduce((a, b) => (density(b, s.bg) < density(a, s.bg) ? b : a)) : null; } });
  return out;
}

export function learnCompose(task) {
  if (task.train.every((p) => sameShape(p.input, p.output))) return null;
  for (const s of stages(task)) {
    const mid = task.train.map((p) => s.f(p.input));
    if (mid.some((m, i) => !m || !sameShape(m, task.train[i].output))) continue;
    const tmid = task.test.map((q) => s.f(q.input));
    if (tmid.some((m) => !m)) continue;
    const t2 = { train: mid.map((m, i) => ({ input: m, output: task.train[i].output })), test: tmid.map((m) => ({ input: m })) };
    if (t2.train.every((p) => same(p.input, p.output))) continue; // stage one alone; the crop learner covers it
    for (const [n2, l2] of [['local', learnLocal], ['tree', learnTree]]) {
      const l = l2(t2);
      if (l) return { name: `compose:${s.name}>${l.name}`, fn: (g) => { const m = s.f(g); return m ? l.fn(m) : null; } };
    }
  }
  return null;
}
LEARNERS.compose = learnCompose;

// Research direction 2: the network trained on the task's own pairs (world/arc-model.js),
// with a step and time budget sized for whole-dataset experiments.
LEARNERS.model = (task) => learnModel(task, { steps: 1500, seconds: 6 });
