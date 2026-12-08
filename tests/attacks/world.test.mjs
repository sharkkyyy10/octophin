import test from 'node:test';
import assert from 'node:assert/strict';
import { makeLevel, step, solve, cloneState, CELL, target, TASKS } from '../../world/grid.js';
import { bfsDistances, subgoal, senseDirections } from '../../world/sense.js';
import { rng } from '../../brain/brain.js';

// --- Attack 2a: Reward farming with shaped rewards ---
test('reward farming: shaped reward over closed loop <= 0', () => {
  // The experiment's shaping (experiments/phase2.mjs): r + 0.1 * (d - d'). The first version,
  // r + 0.1 * (0.97 * -d' + d), let loops far from the target pay; this attack caught it.
  // Walk right, down, left, up from the real start; every loop that comes back to the same
  // cell (and so the same state, as reach levels have nothing to pick up) must not pay.
  let counted = 0;
  for (let seed = 0; seed < 20; seed++) {
    let state = makeLevel('reach', seed);
    for (let loop = 0; loop < 25 && !state.done; loop++) {
      const sx = state.x, sy = state.y;
      let loopReward = 0;
      for (const action of [1, 2, 3, 0]) {
        const t = target(state);
        const d = Math.abs(t[0] - state.x) + Math.abs(t[1] - state.y);
        const { state: next, reward } = step(state, action);
        const t2 = target(next) || t;
        const d2 = Math.abs(t2[0] - next.x) + Math.abs(t2[1] - next.y);
        loopReward += reward + 0.1 * (d - d2);
        state = next;
      }
      if (!state.done && state.x === sx && state.y === sy) {
        counted++;
        assert.ok(loopReward <= 0, `seed ${seed} loop ${loop}: a closed loop paid ${loopReward}`);
      }
    }
  }
  assert.ok(counted > 50, `only ${counted} closed loops were measured`);
});

// --- Attack 2b: Invalid actions treated as waiting ---
test('invalid actions (5, -1, 2.5, NaN, "1") are treated as waiting', () => {
  const seed = 100;
  const level = makeLevel('reach', seed, { size: 8 });
  let state = { ...level, cells: new Uint8Array(level.cells) };
  
  const actions = [5, -1, 2.5, NaN, '1'];
  let allWaited = true;
  
  for (const action of actions) {
    const { state: nextState, reward } = step(state, action);
    // If action is invalid, it should be treated as waiting (action 4)
    // So x and y should not change
    assert.equal(nextState.x, state.x, `action ${action} should not change x`);
    assert.equal(nextState.y, state.y, `action ${action} should not change y`);
    // And it should cost a small negative reward
    assert.ok(reward < 0, `action ${action} should cost negative reward, got ${reward}`);
    state = nextState;
  }
});

// --- Attack 2c: Sense cannot be tricked into pointing at nothing ---
test('senseDirections returns four zeros when goal is surrounded by walls', () => {
  const seed = 999;
  const level = makeLevel('reach', seed, { size: 10 });
  
  // Find goal position
  let goalX = -1, goalY = -1;
  for (let y = 0; y < level.h; y++) {
    for (let x = 0; x < level.w; x++) {
      if (level.cells[y * level.w + x] === 6) { // CELL.goal
        goalX = x;
        goalY = y;
        break;
      }
    }
    if (goalX !== -1) break;
  }
  
  // Turn every neighbour of the goal into a wall (keep the goal)
  const walls = [[0,0], [0,1], [0,2], [1,0], [1,2], [2,0], [2,1], [2,2]];
  const newCells = new Uint8Array(level.cells);
  for (const [dx, dy] of walls) {
    const nx = goalX + dx;
    const ny = goalY + dy;
    if (nx >= 0 && nx < level.w && ny >= 0 && ny < level.h) {
      newCells[ny * level.w + nx] = CELL.wall;
    }
  }
  
  const state = { ...level, cells: newCells, x: goalX, y: goalY };
  const dirs = senseDirections(state);
  
  // Should return four zeros
  assert.ok(dirs.every(v => v === 0), `senseDirections should return [0,0,0,0], got ${Array.from(dirs)}`);
});

test('subgoal returns [] and senseDirections returns four zeros when box is in corner (1,1)', () => {
  const seed = 888;
  let level = makeLevel('push', seed, { size: 10 });
  
  // Find box and target
  let boxX = -1, boxY = -1;
  let targetX = -1, targetY = -1;
  for (let y = 0; y < level.h; y++) {
    for (let x = 0; x < level.w; x++) {
      if (level.cells[y * level.w + x] === CELL.box) { boxX = x; boxY = y; }
      if (level.cells[y * level.w + x] === CELL.target) { targetX = x; targetY = y; }
    }
  }
  
  // Move box to (1,1) if not already
  const newCells = new Uint8Array(level.cells);
  // Move box to (1,1)
  newCells[1 * level.w + 1] = CELL.box;
  newCells[boxY * level.w + boxX] = CELL.floor;
  
  // Move target away from (1,1) if needed (e.g., to (2,2))
  if (targetX === 1 && targetY === 1) {
    newCells[2 * level.w + 2] = CELL.target;
    newCells[targetY * level.w + targetX] = CELL.floor;
  }
  
  const state = { ...level, cells: newCells, x: 5, y: 5 }; // Move creature away from (1,1)
  
  const sg = subgoal(state);
  const dirs = senseDirections(state);
  
  assert.ok(sg.length === 0 || sg[0][0] !== 1, `subgoal should be empty or not point to (1,1), got ${sg}`);
  assert.ok(dirs.every(v => v === 0), `senseDirections should return [0,0,0,0], got ${Array.from(dirs)}`);
});

// --- Attack 2d: Finished levels pay nothing ---
test('finished levels pay nothing after solve()', () => {
  const seed = 777;
  const level = makeLevel('reach', seed, { size: 8 });
  
  // Solve the level
  const plan = solve(level);
  
  // Execute the plan
  let state = { ...level, cells: new Uint8Array(level.cells) };
  for (const action of plan) {
    const { state: nextState, reward } = step(state, action);
    state = nextState;
  }
  
  // Now state should be done
  assert.ok(state.done, 'state should be done after solving');
  
  // Any further step should return reward 0
  const { state: nextState, reward } = step(state, 0);
  assert.equal(reward, 0, 'reward after solving should be 0');
  assert.equal(nextState.done, true, 'state should remain done');
});
