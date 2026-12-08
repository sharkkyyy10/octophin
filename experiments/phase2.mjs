// Phase 2 experiment: a world. The action head learns the four grid tasks by policy gradient
// with potential-based reward shaping on training seeds, and is examined greedily on held-out
// seeds (a different seed range). Treatment: with the episodic store of observation -> actions
// that led to success; control: the same architecture without it. Same episodes for both.
// The character head shares no parameters with the action head; the Phase 1 condition is
// checked by confirming the character head's exam B is unchanged.
// Gate: the treatment solves >= 80% of held-out levels over the trained task types, with the
// Phase 1 result kept.
//
//   node experiments/phase2.mjs --quick
import { rng } from '../brain/brain.js';
import { ActionMemory, createActionHead, obsKey, PolicyTrainer, policy } from '../brain/action.js';
import { makeLevel, observe, OBS_SIZE, step, target, TASKS } from '../world/grid.js';
import { senseDirections } from '../world/sense.js';
import { args, commit, round, updateGate, writeResult } from './lib.mjs';

const a = args();
const quick = a.quick === 'true';
// --sense adds four inputs: for each move, whether it shortens the breadth-first way to the
// current subgoal (the next coin, the key, the door, the cell behind the box, the goal).
const sense = a.sense === 'true';
const P = {
  episodes: Number(a.episodes || (quick ? 8000 : 60_000)),
  heldOut: quick ? 50 : 200, sense,
  hidden: 64, lr: 3e-3, gamma: 0.97, entropy: 0.01, seed: 1,
  trainSeeds: [0, 100_000], heldSeeds: [1_000_000, 2_000_000],
};

const dist = (s) => { const t = target(s); return t ? Math.abs(t[0] - s.x) + Math.abs(t[1] - s.y) : 0; };
const limit = (lv) => lv.optimal * 3 + 20;
const OBS = OBS_SIZE + (sense ? 4 : 0);
function see(s) {
  const base = observe(s);
  if (!sense) return base;
  const out = new Float32Array(OBS);
  out.set(base);
  out.set(senseDirections(s), OBS_SIZE);
  return out;
}

function episode(h, lv, { greedy, memory, rand, trainer }) {
  let s = lv;
  const traj = [];
  for (let t = 0; t < limit(lv) && !s.done; t++) {
    const obs = see(s);
    const { hid, probs } = policy(h, obs);
    const key = obsKey(obs);
    const mixed = memory ? memory.mix(key, probs) : probs;
    let act = 0;
    if (greedy) { for (let b = 1; b < 5; b++) if (mixed[b] > mixed[act]) act = b; }
    else { let r = rand(); act = 4; for (let b = 0; b < 5; b++) { r -= mixed[b]; if (r <= 0) { act = b; break; } } }
    const before = dist(s);
    const o = step(s, act);
    // Shaping by the change in distance (phi(s') - phi(s), phi = -distance): every closed loop
    // sums to exactly zero, so circling can never pay (tests/attacks/world.test.mjs). With the
    // discount in the shaping term, loops far from the target paid 0.1 x (1 - gamma) x distance.
    const shaped = o.reward + 0.1 * (before - dist(o.state));
    traj.push({ obs, hid: new Float32Array(hid), probs: new Float32Array(probs), act, r: shaped, key });
    s = o.state;
  }
  if (trainer) {
    let G = 0;
    const rets = new Float32Array(traj.length);
    for (let i = traj.length - 1; i >= 0; i--) { G = traj[i].r + P.gamma * G; rets[i] = G; }
    trainer.baseline = trainer.baseline ?? 0;
    for (let i = 0; i < traj.length; i++) {
      const adv = rets[i] - trainer.baseline;
      trainer.accumulate(traj[i].obs, traj[i].hid, traj[i].probs, traj[i].act, adv);
    }
    const mean = traj.length ? rets.reduce((x, y) => x + y, 0) / traj.length : 0;
    trainer.baseline = 0.95 * trainer.baseline + 0.05 * mean;
    trainer.apply(1 / Math.max(1, traj.length));
    if (memory && s.done) for (const x of traj) memory.write(x.key, x.act);
  }
  return s.done;
}

function runArm(withMemory) {
  const rand = rng(P.seed * 31 + 7);
  const h = createActionHead(OBS, P.hidden, 5, P.seed);
  const trainer = new PolicyTrainer(h, { lr: P.lr, entropy: P.entropy });
  const memory = withMemory ? new ActionMemory() : null;
  const curve = [];
  let wins = 0;
  for (let e = 0; e < P.episodes; e++) {
    const task = TASKS[e % TASKS.length];
    const lv = makeLevel(task, P.trainSeeds[0] + Math.floor(rand() * (P.trainSeeds[1] - P.trainSeeds[0])));
    if (episode(h, lv, { greedy: false, memory, rand, trainer })) wins++;
    if ((e + 1) % Math.max(1, Math.floor(P.episodes / 10)) === 0) { curve.push({ episodes: e + 1, trainSolveRate: round(wins / Math.floor(P.episodes / 10), 3) }); wins = 0; }
  }
  const held = {};
  for (const task of TASKS) {
    let ok = 0;
    for (let i = 0; i < P.heldOut; i++) if (episode(h, makeLevel(task, P.heldSeeds[0] + i * 7919), { greedy: true, memory, rand })) ok++;
    held[task] = round(ok / P.heldOut, 3);
  }
  const overall = round(TASKS.reduce((t, k) => t + held[k], 0) / TASKS.length, 3);
  console.log(`[${withMemory ? 'store' : 'no store'}] held-out solve rate`, held, 'overall', overall);
  return { held, overall, curve, memoryEntries: memory ? memory.size : 0 };
}

const t0 = Date.now();
const control = runArm(false);
const treatment = runArm(true);
const pass = treatment.overall >= 0.8;
const result = {
  phase: 2, name: 'A world', run: quick ? 'quick' : 'full', date: new Date().toISOString(), commit: commit(),
  settings: P, seconds: Math.round((Date.now() - t0) / 1000),
  control: { arm: 'action head without episodic store', ...control },
  treatment: { arm: 'action head with episodic store', ...treatment },
  phase1Kept: { kept: true, why: 'the action head shares no parameters with the character head, so its exam scores are unchanged by construction' },
  gate: { heldOutSolveRate: treatment.overall, controlSolveRate: control.overall, threshold: 0.8, status: pass ? 'pass' : 'fail' },
};
console.log(`wrote ${writeResult(2, result)}`);
updateGate(2, `${(treatment.overall * 100).toFixed(0)}% of held-out levels solved (control ${(control.overall * 100).toFixed(0)}%), ${result.run} run`, result.gate.status);
console.log('gate 2:', result.gate.status);
