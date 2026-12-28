// grow.js — neurogenesis during training: split the arm the gate relies on most into two (addArm,
// which keeps predictions unchanged at birth apart from a tiny tie-breaking noise) and carry the
// optimiser's memory across, so the grown creature keeps training smoothly instead of restarting
// Adam from zero. The new arm inherits the moments of the arm it was split from.
import * as B from './brain.js';

// Returns { brain, trainer, split }. `tokens` and `positions` are a sample of current training
// data used to measure which arm the gate trusts most.
export function growBusiestArm(brain, trainer, tokens, positions, rand, noise = 1e-3) {
  const usage = B.armUsage(brain, tokens, positions);
  const k = usage.indexOf(Math.max(...usage));
  const grown = B.addArm(brain, k, rand, noise);
  const next = new B.Trainer(grown, { lr: trainer.lr, clip: trainer.clip, wd: trainer.wd });
  const Lo = B.layout(brain.cfg), Ln = B.layout(grown.cfg), A = brain.cfg.A;
  for (const key of ['m', 'v']) {
    const o = trainer[key], n = next[key];
    n.set(o.subarray(Lo.E, Lo.E + brain.cfg.V * brain.cfg.d), Ln.E);      // embeddings
    n.set(o.subarray(Lo.Wg, Lo.Wg + A * Lo.C), Ln.Wg);                     // gate rows of the old arms
    n.set(o.subarray(Lo.bg, Lo.bg + A), Ln.bg);                            // gate biases of the old arms
    n.set(o.subarray(Lo.Wg + k * Lo.C, Lo.Wg + (k + 1) * Lo.C), Ln.Wg + A * Ln.C); // gate row of the new arm
    n[Ln.bg + A] = o[Lo.bg + k];                                           // gate bias of the new arm
    for (let a = 0; a < A; a++) n.set(o.subarray(Lo.arms[a].start, Lo.arms[a].end), Ln.arms[a].start);
    n.set(o.subarray(Lo.arms[k].start, Lo.arms[k].end), Ln.arms[A].start);
  }
  next.t = trainer.t;
  return { brain: grown, trainer: next, split: k };
}
