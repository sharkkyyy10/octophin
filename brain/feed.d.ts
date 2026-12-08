import type { Creature } from "./brain.js";

export interface ArmUpdate {
  gen: number;
  hemisphere: "L" | "R";
  arm: number;
  scale: number;
  q: string;
  seed: number;
  steps: number;
}
export interface Progress {
  steps: number;
  elapsed: number;
  bpc: number;
}
export interface TrainArmOptions {
  seconds?: number;
  steps?: number;
  lr?: number;
  batch?: number;
  seed?: number;
  arm?: number;
  now?: () => number;
  onProgress?: (p: Progress) => void;
}
export declare function pickArm(arms: number, rand: () => number): number;
export declare function trainArm(
  creature: Creature,
  hemisphere: "L" | "R",
  gen: number,
  lesson: string,
  opts?: TrainArmOptions,
): { update: ArmUpdate; steps: number; bpc: number };
export declare function updateDistance(a: { q: string; scale: number }, b: { q: string; scale: number }): number;
