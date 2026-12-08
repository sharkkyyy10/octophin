// Module Web Worker: trains one arm off the main thread. Started only by the Feed button.
import * as B from "../../brain/brain.js";
import { trainOneArm } from "./trainer";

export interface FeedRequest {
  creature: ArrayBuffer;
  hemisphere: "L" | "R";
  gen: number;
  lesson: string;
  seconds: number;
}

self.onmessage = (ev: MessageEvent<FeedRequest>) => {
  const req = ev.data;
  try {
    const creature = B.deserializeCreature(new Uint8Array(req.creature));
    const out = trainOneArm(creature, req.hemisphere, req.gen, req.lesson, {
      seconds: req.seconds,
      lr: 1e-3,
      onProgress: (p) => self.postMessage({ type: "progress", ...p }),
    });
    self.postMessage({ type: "done", update: out.update, steps: out.steps, bpc: out.bpc });
  } catch (e) {
    self.postMessage({ type: "error", message: e instanceof Error ? e.message : String(e) });
  }
};
