// Phase 2 world: deterministic, always solvable levels; rules that cannot be gamed for reward.
import test from 'node:test';
import assert from 'node:assert/strict';
import { makeLevel, solve, step, observe, render, TASKS, CELL, OBS_SIZE, cloneState } from '../world/grid.js';
import { createActionHead, policy, PolicyTrainer, ActionMemory, obsKey } from '../brain/action.js';

const play = (s, plan) => { let r = 0; for (const a of plan) { const o = step(s, a); s = o.state; r += o.reward; } return { s, r }; };

test('the same task and seed give the same level; different seeds differ', () => {
  for (const t of TASKS) {
    assert.equal(render(makeLevel(t, 5)), render(makeLevel(t, 5)));
    assert.notEqual(render(makeLevel(t, 5)), render(makeLevel(t, 6)));
  }
});

test('every generated level is solvable, sized 8 to 16, and its shortest plan really solves it', () => {
  for (const t of TASKS) for (let seed = 0; seed < 25; seed++) {
    const lv = makeLevel(t, seed);
    assert.ok(lv.w >= 8 && lv.w <= 16 && lv.h === lv.w, `${t} ${seed} size ${lv.w}`);
    const plan = solve(lv);
    assert.ok(plan && plan.length === lv.optimal && plan.length > 0, `${t} ${seed}`);
    assert.equal(play(lv, plan).s.done, true);
  }
});

test('impossible levels are detected: walled-in goals and boxes stuck in corners have no plan', () => {
  const lv = makeLevel('reach', 1, { size: 8 });
  const s = cloneState(lv);
  const g = s.cells.indexOf(CELL.goal), w = s.w;
  for (const d of [-1, 1, -w, w]) if (s.cells[g + d] !== CELL.goal) s.cells[g + d] = CELL.wall;
  assert.equal(solve(s), null);
  const p = cloneState(makeLevel('push', 2, { size: 8 }));
  const b = p.cells.indexOf(CELL.box);
  p.cells[b] = CELL.floor;
  p.cells[1 * p.w + 1] = CELL.box; // top-left corner: can never move
  if (p.x === 1 && p.y === 1) p.x = 2;
  assert.equal(solve(p), null);
});

test('reward cannot be farmed: waiting and bumping walls cost a little, collected items vanish', () => {
  const lv = makeLevel('collect', 3);
  let s = lv, total = 0;
  for (let i = 0; i < 50; i++) { const o = step(s, 4); s = o.state; total += o.reward; }
  assert.ok(total < 0);
  const plan = solve(lv);
  const done = play(lv, plan);
  assert.equal(done.s.coins, 0);
  const again = step(done.s, 0);
  assert.equal(again.reward, 0, 'a finished episode pays nothing more');
  assert.ok(done.r <= 1 + 0.2 * 4 + 1e-9, `total reward ${done.r} exceeds what the level holds`);
});

test('doors open only with a key and use it up', () => {
  const lv = makeLevel('unlock', 4);
  const plan = solve(lv);
  const end = play(lv, plan).s;
  assert.equal(end.done, true);
  assert.equal(end.keys, 0);
  assert.equal(end.cells.indexOf(CELL.door), -1);
});

test('held-out seeds never repeat a training level', () => {
  const train = new Set(), held = [];
  for (let s = 0; s < 40; s++) train.add(render(makeLevel('reach', s)));
  for (let s = 1_000_000; s < 1_000_040; s++) held.push(render(makeLevel('reach', s)));
  assert.ok(held.every((h) => !train.has(h)));
});

test('observations have the advertised size and the policy is a distribution', () => {
  const lv = makeLevel('push', 7);
  const obs = observe(lv);
  assert.equal(obs.length, OBS_SIZE);
  const h = createActionHead(OBS_SIZE, 16, 5, 1);
  const { probs } = policy(h, obs);
  assert.ok(Math.abs(probs.reduce((a, b) => a + b, 0) - 1) < 1e-6);
});

test('policy gradient makes a rewarded action more likely; memory mixing stays a distribution', () => {
  const h = createActionHead(OBS_SIZE, 16, 5, 2);
  const tr = new PolicyTrainer(h, { lr: 1e-2, entropy: 0 });
  const obs = observe(makeLevel('reach', 1));
  const before = policy(h, obs).probs[1];
  for (let i = 0; i < 50; i++) { const { hid, probs } = policy(h, obs); tr.accumulate(obs, hid, probs, 1, 1); tr.apply(); }
  assert.ok(policy(h, obs).probs[1] > before + 0.2);
  const mem = new ActionMemory(3);
  for (let i = 0; i < 10; i++) mem.write(obsKey(obs), 2);
  const mixed = mem.mix(obsKey(obs), policy(h, obs).probs);
  assert.ok(Math.abs(mixed.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  for (let i = 0; i < 10; i++) mem.write(i, 0);
  assert.equal(mem.size, 3);
});
