// Type declarations for brain.js, so the TypeScript site type-checks against the same
// file that CI runs in Node.

export declare const VOCAB: number;

export interface BrainConfig {
  V: number;
  n: number;
  d: number;
  H: number;
  A: number;
}

export interface Brain {
  cfg: BrainConfig;
  params: Float32Array;
}

export interface ArmLayout {
  start: number;
  W1: number;
  b1: number;
  W2: number;
  b2: number;
  end: number;
}

export interface Layout {
  C: number;
  E: number;
  Wg: number;
  bg: number;
  arms: ArmLayout[];
  size: number;
}

export interface Scratch {
  x: Float32Array;
  z: Float32Array;
  g: Float32Array;
  h: Float32Array;
  o: Float32Array;
  p: Float32Array;
  dl: Float32Array;
  dg: Float32Array;
  dh: Float32Array;
  dx: Float32Array;
}

export interface CreatureMeta {
  name?: string;
  gen?: number;
  stage?: number;
  awake?: "L" | "R";
  born?: string;
  sleeps?: number;
  [key: string]: unknown;
}

export interface Creature {
  meta: CreatureMeta;
  hemis: Record<string, Brain>;
}

export interface TrainMask {
  embed?: boolean;
  gate?: boolean;
  arms?: number[] | null;
}

export interface TrainerOptions {
  lr?: number;
  train?: TrainMask;
  clip?: number;
  wd?: number;
}

export interface StepOptions {
  teacher?: Brain | null;
  alpha?: number;
}

export type Tokens = Uint8Array | ArrayLike<number>;

export declare function encode(text: string): Uint8Array;
export declare function decode(ids: Iterable<number>): string;
export declare function rng(seed: number): () => number;
export declare const DEFAULT_CFG: BrainConfig;
export declare function layout(cfg: BrainConfig): Layout;
export declare function createBrain(cfg?: BrainConfig, seed?: number): Brain;
export declare function cloneBrain(b: Brain): Brain;
export declare function paramCount(b: Brain): number;
export declare function makeScratch(cfg: BrainConfig): Scratch;
export declare function forwardInto(b: Brain, L: Layout, tokens: Tokens, pos: number, S: Scratch): Float32Array;

export declare class Trainer {
  constructor(brain: Brain, options?: TrainerOptions);
  brain: Brain;
  lr: number;
  clip: number;
  wd: number;
  ranges: Array<[number, number]>;
  G: Float32Array;
  t: number;
  step(batchTok: Tokens[], batchPos: number[], opts?: StepOptions): number;
  applyAdam(): void;
}

export declare function evaluate(b: Brain, tokens: Tokens, positions: number[]): number;
export declare function armUsage(b: Brain, tokens: Tokens, positions: number[]): number[];
export declare function generate(
  b: Brain,
  prompt: string,
  length?: number,
  temperature?: number,
  rand?: () => number,
): string;
export declare function addArm(b: Brain, k: number, rand?: () => number, noise?: number): Brain;
export declare function widenArms(b: Brain, H2: number, rand?: () => number, scale?: number): Brain;
export declare function armSlice(b: Brain, a: number): Float32Array;
export declare function quantizeDelta(
  after: Float32Array,
  before: Float32Array,
): { scale: number; q: Int8Array };
export declare function dequantize(q: Int8Array, scale: number): Float32Array;
export declare function bytesToBase64(bytes: ArrayBufferView): string;
export declare function base64ToBytes(b64: string): Uint8Array;
export declare function serializeCreature(creature: Creature): Uint8Array;
export declare function deserializeCreature(bytes: Uint8Array | ArrayBuffer): Creature;
