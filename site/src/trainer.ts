// The browser's side of feeding: the shared, deterministic training core.
import type * as B from "../../brain/brain.js";
import { type ArmUpdate, type Progress, pickArm, trainArm } from "../../brain/feed.js";

export type { ArmUpdate, Progress };
export { pickArm };

export interface TrainOptions {
  seconds: number;
  lr?: number;
  batch?: number;
  seed?: number;
  arm?: number;
  now?: () => number;
  onProgress?: (p: Progress) => void;
}

export function trainOneArm(
  creature: B.Creature,
  hemisphere: "L" | "R",
  gen: number,
  lesson: string,
  opts: TrainOptions,
): { update: ArmUpdate; steps: number; bpc: number } {
  return trainArm(creature, hemisphere, gen, lesson, opts);
}
