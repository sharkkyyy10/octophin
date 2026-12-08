// grid.js — Octophin's sandbox world (Phase 2). Pure JavaScript, zero dependencies; the
// same file runs in Node and browsers. Levels come from a seeded generator and every level
// is proven solvable by breadth-first search before it is handed out.
//
// Cells: floor, wall, key, door (locked), box, target (box goal), goal (exit), coin.
// Tasks:  reach   walk to the goal
//         collect pick up every coin
//         unlock  pick up the key, open the door, reach the goal behind it
//         push    push the box onto the target
// Actions: 0 up, 1 right, 2 down, 3 left, 4 wait.
import { rng } from '../brain/brain.js';

export const CELL = { floor: 0, wall: 1, key: 2, door: 3, box: 4, target: 5, goal: 6, coin: 7 };
export const TASKS = ['reach', 'collect', 'unlock', 'push'];
export const ACTIONS = 5;
const DX = [0, 1, 0, -1, 0];
const DY = [-1, 0, 1, 0, 0];

function emptyLevel(w, h) {
  const cells = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (x === 0 || y === 0 || x === w - 1 || y === h - 1) cells[y * w + x] = CELL.wall;
  return cells;
}

// State: { w, h, cells (Uint8Array, mutable), x, y, keys, coins, done, steps, task }
export function cloneState(s) {
  return { ...s, cells: new Uint8Array(s.cells) };
}

export function step(s, action) {
  if (s.done) return { state: s, reward: 0 };
  const n = cloneState(s);
  n.steps++;
  if (!Number.isInteger(action) || action < 0 || action >= ACTIONS) action = 4;
  const nx = n.x + DX[action], ny = n.y + DY[action];
  const at = (x, y) => n.cells[y * n.w + x];
  const set = (x, y, v) => { n.cells[y * n.w + x] = v; };
  let reward = -0.01;
  if (action !== 4 && nx >= 0 && ny >= 0 && nx < n.w && ny < n.h) {
    const c = at(nx, ny);
    if (c === CELL.door && n.keys > 0) { set(nx, ny, CELL.floor); n.keys--; reward += 0.1; }
    else if (c === CELL.box) {
      const bx = nx + DX[action], by = ny + DY[action];
      const beyond = bx >= 0 && by >= 0 && bx < n.w && by < n.h ? at(bx, by) : CELL.wall;
      if (beyond === CELL.floor || beyond === CELL.target) {
        set(bx, by, CELL.box);
        set(nx, ny, n.under ? n.under : CELL.floor);
        n.under = beyond === CELL.target ? CELL.target : 0;
        n.boxOnTarget = beyond === CELL.target;
        n.x = nx; n.y = ny;
      }
    } else if (c !== CELL.wall && c !== CELL.door) {
      n.x = nx; n.y = ny;
      if (c === CELL.key) { n.keys++; set(nx, ny, CELL.floor); reward += 0.1; }
      if (c === CELL.coin) { n.coins--; set(nx, ny, CELL.floor); reward += 0.2; }
    }
  }
  if (solved(n)) { n.done = true; reward += 1; }
  return { state: n, reward };
}

export function solved(s) {
  if (s.task === 'collect') return s.coins === 0;
  if (s.task === 'push') return !!s.boxOnTarget;
  return s.cells[s.y * s.w + s.x] === CELL.goal;
}

function stateKey(s) {
  let box = -1;
  if (s.task === 'push') box = s.cells.indexOf(CELL.box);
  let coinMask = 0;
  if (s.task === 'collect') { let i = 0; for (const c of s.cells) { if (c === CELL.coin) coinMask |= 1 << (i % 30); i++; } }
  return `${s.x},${s.y},${s.keys},${box},${coinMask},${s.cells.indexOf(CELL.door)}`;
}

// Breadth-first search over states; returns the shortest action sequence, or null.
export function solve(start, maxStates = 200_000) {
  if (solved(start)) return [];
  const seen = new Set([stateKey(start)]);
  let frontier = [{ s: start, path: [] }];
  while (frontier.length && seen.size < maxStates) {
    const next = [];
    for (const { s, path } of frontier) {
      for (let a = 0; a < 4; a++) {
        const { state } = step(s, a);
        const k = stateKey(state);
        if (seen.has(k)) continue;
        seen.add(k);
        const p = [...path, a];
        if (state.done) return p;
        next.push({ s: state, path: p });
      }
    }
    frontier = next;
  }
  return null;
}

function freeCells(cells, w, h) {
  const out = [];
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) if (cells[y * w + x] === CELL.floor) out.push([x, y]);
  return out;
}

// A seeded level for `task`. Same (task, seed, size) always gives the same level.
export function makeLevel(task, seed, { size = null, maxTries = 200 } = {}) {
  if (!TASKS.includes(task)) throw new Error(`unknown task ${task}`);
  const rand = rng((seed >>> 0) * 2654435761 + TASKS.indexOf(task) + 1);
  for (let tries = 0; tries < maxTries; tries++) {
    const w = size ?? 8 + Math.floor(rand() * 9), h = w;
    const cells = emptyLevel(w, h);
    const walls = Math.floor((w - 2) * (h - 2) * (0.08 + rand() * 0.1));
    for (let i = 0; i < walls; i++) cells[(1 + Math.floor(rand() * (h - 2))) * w + 1 + Math.floor(rand() * (w - 2))] = CELL.wall;
    let free = freeCells(cells, w, h);
    const take = () => free.splice(Math.floor(rand() * free.length), 1)[0];
    if (free.length < 8) continue;
    const [px, py] = take();
    const s = { w, h, cells, x: px, y: py, keys: 0, coins: 0, done: false, steps: 0, task, under: 0, boxOnTarget: false };
    if (task === 'reach') { const [gx, gy] = take(); cells[gy * w + gx] = CELL.goal; }
    if (task === 'collect') { const n = 2 + Math.floor(rand() * 3); for (let i = 0; i < n; i++) { const [cx, cy] = take(); cells[cy * w + cx] = CELL.coin; } s.coins = n; }
    if (task === 'unlock') {
      // a wall line with one door splits the room; key on the player's side, goal beyond
      const vertical = rand() < 0.5, line = 2 + Math.floor(rand() * (w - 4));
      for (let i = 1; i < w - 1; i++) cells[vertical ? i * w + line : line * w + i] = CELL.wall;
      const d = 1 + Math.floor(rand() * (w - 2));
      cells[vertical ? d * w + line : line * w + d] = CELL.door;
      const side = (x, y) => Math.sign(vertical ? x - line : y - line);
      free = freeCells(cells, w, h);
      const mine = free.filter(([x, y]) => side(x, y) === side(px, py) && !(x === px && y === py));
      const other = free.filter(([x, y]) => side(x, y) === -side(px, py));
      if (side(px, py) === 0 || !mine.length || !other.length) continue;
      const [kx, ky] = mine[Math.floor(rand() * mine.length)];
      const [gx, gy] = other[Math.floor(rand() * other.length)];
      cells[ky * w + kx] = CELL.key; cells[gy * w + gx] = CELL.goal;
    }
    if (task === 'push') {
      const inner = free.filter(([x, y]) => x > 1 && y > 1 && x < w - 2 && y < h - 2);
      if (inner.length < 2) continue;
      const [bx, by] = inner.splice(Math.floor(rand() * inner.length), 1)[0];
      const [tx, ty] = inner[Math.floor(rand() * inner.length)];
      cells[by * w + bx] = CELL.box; cells[ty * w + tx] = CELL.target;
    }
    const plan = solve(s);
    if (plan && plan.length > 0) return { ...s, optimal: plan.length, seed, tries };
  }
  throw new Error(`no solvable ${task} level for seed ${seed}`);
}

// What the agent sees: a (2r+1)^2 egocentric window of one-hot cells, its inventory, the task,
// and the sign of the direction to the current target (the nearest coin, key, door, box, goal).
export const VIEW_R = 3;
export const OBS_SIZE = (2 * VIEW_R + 1) ** 2 * 8 + 2 + TASKS.length + 4;

function nearest(s, kinds) {
  let best = null, bd = Infinity;
  for (let y = 0; y < s.h; y++) for (let x = 0; x < s.w; x++) {
    if (!kinds.includes(s.cells[y * s.w + x])) continue;
    const d = Math.abs(x - s.x) + Math.abs(y - s.y);
    if (d < bd) { bd = d; best = [x, y]; }
  }
  return best;
}

export function target(s) {
  if (s.task === 'collect') return nearest(s, [CELL.coin]);
  if (s.task === 'unlock') return s.keys > 0 ? nearest(s, [CELL.door]) || nearest(s, [CELL.goal]) : nearest(s, [CELL.key]) || nearest(s, [CELL.goal]);
  if (s.task === 'push') return nearest(s, [CELL.box]);
  return nearest(s, [CELL.goal]);
}

export function observe(s, out = new Float32Array(OBS_SIZE)) {
  out.fill(0);
  let o = 0;
  for (let dy = -VIEW_R; dy <= VIEW_R; dy++) for (let dx = -VIEW_R; dx <= VIEW_R; dx++) {
    const x = s.x + dx, y = s.y + dy;
    const c = x < 0 || y < 0 || x >= s.w || y >= s.h ? CELL.wall : s.cells[y * s.w + x];
    out[o + c] = 1;
    o += 8;
  }
  out[o++] = Math.min(1, s.keys);
  out[o++] = s.task === 'collect' ? Math.min(1, s.coins / 4) : 0;
  out[o + TASKS.indexOf(s.task)] = 1;
  o += TASKS.length;
  const t = target(s);
  if (t) { out[o] = t[0] > s.x ? 1 : 0; out[o + 1] = t[0] < s.x ? 1 : 0; out[o + 2] = t[1] > s.y ? 1 : 0; out[o + 3] = t[1] < s.y ? 1 : 0; }
  return out;
}

export function render(s) {
  const ch = ['.', '#', 'k', 'D', 'B', 'x', 'G', 'c'];
  const rows = [];
  for (let y = 0; y < s.h; y++) {
    let r = '';
    for (let x = 0; x < s.w; x++) r += x === s.x && y === s.y ? '@' : ch[s.cells[y * s.w + x]];
    rows.push(r);
  }
  return rows.join('\n');
}
