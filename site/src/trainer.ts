// One visitor's contribution: train exactly one arm of the awake hemisphere on the public
// lesson for a fixed time, then quantise the change to that arm for the relay.
import * as B from "../../brain/brain.js";

export interface ArmUpdate {
  gen: number;
  hemisphere: "L" | "R";
  arm: number;
  scale: number;
  q: string;
}

export interface Progress {
  steps: number;
  elapsed: number;
  bpc: number;
}

export interface TrainOptions {
  seconds: number;
  lr?: number;
  batch?: number;
  seed?: number;
  arm?: number;
  now?: () => number;
  onProgress?: (p: Progress) => void;
}

export function pickArm(arms: number, rand: () => number): number {
  return Math.min(arms - 1, Math.floor(rand() * arms));
}

export function trainOneArm(
  creature: B.Creature,
  hemisphere: "L" | "R",
  gen: number,
  lesson: string,
  opts: TrainOptions,
): { update: ArmUpdate; steps: number; bpc: number } {
  const brain0 = creature.hemis[hemisphere];
  if (!brain0) throw new Error(`no ${hemisphere} hemisphere`);
  const brain = B.cloneBrain(brain0);
  const n = brain.cfg.n;
  const tokens = B.encode(lesson);
  if (tokens.length < n + 2) throw new Error("the lesson is too short to learn from");
  const rand = B.rng(opts.seed ?? Math.floor(Math.random() * 2 ** 31));
  const arm = opts.arm ?? pickArm(brain.cfg.A, rand);
  const before = new Float32Array(B.armSlice(brain, arm));
  const trainer = new B.Trainer(brain, {
    lr: opts.lr ?? 1e-3,
    train: { embed: false, gate: false, arms: [arm] },
  });
  const now = opts.now ?? (() => performance.now());
  const batch = opts.batch ?? 32;
  const t0 = now();
  let steps = 0;
  let running = 0;
  let lastReport = t0;
  while (now() - t0 < opts.seconds * 1000) {
    const toks: Uint8Array[] = [];
    const poss: number[] = [];
    for (let i = 0; i < batch; i++) {
      toks.push(tokens);
      poss.push(n + Math.floor(rand() * (tokens.length - n)));
    }
    const loss = trainer.step(toks, poss);
    running = steps === 0 ? loss : running * 0.95 + loss * 0.05;
    steps++;
    const t = now();
    if (opts.onProgress && t - lastReport > 250) {
      lastReport = t;
      opts.onProgress({ steps, elapsed: (t - t0) / 1000, bpc: running / Math.LN2 });
    }
  }
  const { scale, q } = B.quantizeDelta(B.armSlice(brain, arm), before);
  return {
    update: { gen, hemisphere, arm, scale, q: B.bytesToBase64(q) },
    steps,
    bpc: running / Math.LN2,
  };
}
