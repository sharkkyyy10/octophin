// Phase 2 sense of direction: breadth-first distances to the current subgoal and, for each of
// the four moves, whether it brings the creature strictly closer.
import test from 'node:test';
import assert from 'node:assert/strict';
import { makeLevel, step, solve, CELL, TASKS, cloneState } from '../world/grid.js';
import { bfsDistances, subgoal, senseDirections } from '../world/sense.js';

// A hand-made 7x7 room: '#' wall, '.' floor, '@' player, 'G' goal, 'k' key, 'D' door, 'B' box, 'x' target, 'c' coin
function room(rows, task) {
  const h = rows.length, w = rows[0].length;
  const map = { '#': CELL.wall, '.': CELL.floor, G: CELL.goal, k: CELL.key, D: CELL.door, B: CELL.box, x: CELL.target, c: CELL.coin, '@': CELL.floor };
  const cells = new Uint8Array(w * h);
  let px = 0, py = 0, coins = 0;
  rows.forEach((r, y) => [...r].forEach((ch, x) => { cells[y * w + x] = map[ch]; if (ch === '@') { px = x; py = y; } if (ch === 'c') coins++; }));
  return { w, h, cells, x: px, y: py, keys: 0, coins, done: false, steps: 0, task, under: 0, boxOnTarget: false };
}

test('distances go around walls and are -1 where the target cannot be reached', () => {
  const s = room(['#######', '#@..#G#', '#.#.#.#', '#.#...#', '#######'], 'reach');
  const d = bfsDistances(s, [[5, 1]]);
  assert.equal(d[1 * s.w + 5], 0);
  assert.equal(d[3 * s.w + 5], 2);
  assert.equal(d[1 * s.w + 1], 8);
  assert.equal(d[0], -1, 'walls are unreachable');
  const sealed = room(['#####', '#@#G#', '#####'], 'reach');
  assert.equal(bfsDistances(sealed, [[3, 1]])[1 * sealed.w + 1], -1);
});

test('locked doors block until the creature holds a key; boxes always block walking', () => {
  const s = room(['#######', '#@.D.G#', '#######'], 'unlock');
  assert.equal(bfsDistances(s, [[5, 1]])[1 * s.w + 1], -1);
  s.keys = 1;
  assert.equal(bfsDistances(s, [[5, 1]])[1 * s.w + 1], 4);
  const b = room(['#######', '#@.B.G#', '#######'], 'reach');
  assert.equal(bfsDistances(b, [[5, 1]])[1 * b.w + 1], -1);
});

test('subgoals follow the task: goal, nearest coins, key then door then goal', () => {
  assert.deepEqual(subgoal(room(['#####', '#@.G#', '#####'], 'reach')), [[3, 1]]);
  const coins = subgoal(room(['######', '#c@.c#', '######'], 'collect'));
  assert.deepEqual(coins.map((c) => c.join(',')).sort(), ['1,1', '4,1']);
  const u = room(['#######', '#k@D.G#', '#######'], 'unlock');
  assert.deepEqual(subgoal(u), [[1, 1]]);
  u.keys = 1; u.cells[1 * u.w + 1] = CELL.floor;
  assert.deepEqual(subgoal(u), [[3, 1]]);
  u.keys = 0; u.cells[1 * u.w + 3] = CELL.floor;
  assert.deepEqual(subgoal(u), [[5, 1]]);
});

test('for push, the subgoal is the cell behind the box, then the box itself once there', () => {
  // box at (3,2), target at (3,4): the box must move down, so stand above it at (3,1)
  const s = room(['#######', '#@....#', '#..B..#', '#.....#', '#..x..#', '#######'], 'push');
  assert.deepEqual(subgoal(s), [[3, 1]]);
  const at = cloneState(s); at.x = 3; at.y = 1;
  assert.deepEqual(subgoal(at), [[3, 2]], 'standing behind the box, step into it to push');
});

test('senseDirections marks exactly the moves that shorten the way (up, right, down, left)', () => {
  const s = room(['#######', '#.....#', '#..@..#', '#.....#', '#....G#', '#######'], 'reach');
  const d = senseDirections(s);
  assert.equal(d.length, 4);
  assert.deepEqual([...d], [0, 1, 1, 0]);
  const none = room(['#####', '#@#G#', '#####'], 'reach');
  assert.deepEqual([...senseDirections(none)], [0, 0, 0, 0], 'no way, no hint');
});

test('following the sense always solves reach, collect and unlock levels', () => {
  for (const task of ['reach', 'collect', 'unlock']) {
    for (let seed = 0; seed < 15; seed++) {
      let s = makeLevel(task, seed);
      for (let t = 0; t < 400 && !s.done; t++) {
        const d = senseDirections(s);
        const a = [0, 1, 2, 3].find((i) => d[i] === 1);
        assert.notEqual(a, undefined, `${task} ${seed}: no direction at step ${t}`);
        s = step(s, a).state;
      }
      assert.ok(s.done, `${task} ${seed} not solved by following the sense`);
    }
  }
});

test('the sense never reads anything but the current state (same state, same answer)', () => {
  const lv = makeLevel('push', 3);
  assert.deepEqual([...senseDirections(lv)], [...senseDirections(cloneState(lv))]);
  assert.ok(solve(lv));
  assert.ok(TASKS.includes(lv.task));
});
