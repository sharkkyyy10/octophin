// sense.js — a sense of direction for the grid world (Phase 2). For each of the four moves,
// does it bring the creature closer to its current subgoal along a breadth-first shortest way?
// It reads only the current state. Pure JavaScript, zero dependencies.
import { CELL } from './grid.js';

const DX = [0, 1, 0, -1];
const DY = [-1, 0, 1, 0];

function passable(state, c) {
  if (c === CELL.wall || c === CELL.box) return false;
  if (c === CELL.door) return state.keys > 0;
  return true;
}

// Distances from every cell to the nearest target cell; -1 where unreachable.
export function bfsDistances(state, targets) {
  const { w, h, cells } = state;
  const dist = new Int32Array(w * h).fill(-1);
  const queue = [];
  for (const [x, y] of targets) {
    if (x < 0 || y < 0 || x >= w || y >= h) continue;
    const i = y * w + x;
    if (dist[i] === -1) { dist[i] = 0; queue.push(i); }
  }
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q], x = i % w, y = (i / w) | 0;
    for (let d = 0; d < 4; d++) {
      const nx = x + DX[d], ny = y + DY[d];
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
      const j = ny * w + nx;
      if (dist[j] !== -1 || !passable(state, cells[j])) continue;
      dist[j] = dist[i] + 1;
      queue.push(j);
    }
  }
  return dist;
}

function cellsOf(state, kind) {
  const out = [];
  for (let y = 0; y < state.h; y++) for (let x = 0; x < state.w; x++) if (state.cells[y * state.w + x] === kind) out.push([x, y]);
  return out;
}

// First move of a shortest path for the box to its target, or -1.
function boxMove(state, box, target) {
  const { w, h, cells } = state;
  const free = (x, y) => x >= 0 && y >= 0 && x < w && y < h && (cells[y * w + x] === CELL.floor || cells[y * w + x] === CELL.target || (x === box[0] && y === box[1]));
  const stand = (x, y) => x >= 0 && y >= 0 && x < w && y < h && cells[y * w + x] !== CELL.wall && !(cells[y * w + x] === CELL.box && !(x === box[0] && y === box[1]));
  const start = box[1] * w + box[0], goal = target[1] * w + target[0];
  const first = new Int32Array(w * h).fill(-2);
  first[start] = -1;
  const queue = [start];
  for (let q = 0; q < queue.length; q++) {
    const i = queue[q], x = i % w, y = (i / w) | 0;
    if (i === goal) return first[i];
    for (let d = 0; d < 4; d++) {
      const nx = x + DX[d], ny = y + DY[d], sx = x - DX[d], sy = y - DY[d];
      if (!free(nx, ny) || !stand(sx, sy)) continue;
      const j = ny * w + nx;
      if (first[j] !== -2) continue;
      first[j] = first[i] === -1 ? d : first[i];
      queue.push(j);
    }
  }
  return -1;
}

export function subgoal(state) {
  switch (state.task) {
    case 'collect': return cellsOf(state, CELL.coin);
    case 'unlock': {
      const keys = cellsOf(state, CELL.key), doors = cellsOf(state, CELL.door);
      if (keys.length && state.keys === 0) return keys;
      if (doors.length) return doors;
      return cellsOf(state, CELL.goal);
    }
    case 'push': {
      const [box] = cellsOf(state, CELL.box), [target] = cellsOf(state, CELL.target);
      if (!box || !target) return [];
      const d = boxMove(state, box, target);
      if (d < 0) return [];
      const standing = [box[0] - DX[d], box[1] - DY[d]];
      return state.x === standing[0] && state.y === standing[1] ? [box] : [standing];
    }
    default: return cellsOf(state, CELL.goal);
  }
}

export function senseDirections(state) {
  const out = new Float32Array(4);
  const goals = subgoal(state);
  if (!goals.length) return out;
  const { w, h } = state;
  const isGoal = new Set(goals.map(([x, y]) => y * w + x));
  const dist = bfsDistances(state, goals);
  let here = dist[state.y * w + state.x];
  if (here === -1) {
    for (let d = 0; d < 4; d++) {
      const nx = state.x + DX[d], ny = state.y + DY[d];
      if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
      const v = dist[ny * w + nx];
      if (v >= 0 && (here === -1 || v + 1 < here)) here = v + 1;
    }
  }
  for (let d = 0; d < 4; d++) {
    const nx = state.x + DX[d], ny = state.y + DY[d];
    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
    const j = ny * w + nx;
    if (isGoal.has(j) || (here >= 0 && dist[j] >= 0 && dist[j] < here)) out[d] = 1;
  }
  return out;
}
