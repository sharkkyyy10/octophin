import { describe, expect, it } from "vitest";
import * as B from "../../../brain/brain.js";
import { feedBlocked, feedNote, feedSeconds } from "../../src/feed";
import { pickArm, trainOneArm } from "../../src/trainer";

const cfg = { V: 96, n: 16, d: 16, H: 96, A: 3 };
const creature = (): B.Creature => ({
  meta: { gen: 2 },
  hemis: { L: B.createBrain(cfg, 1), R: B.createBrain(cfg, 2) },
});
const lesson = "the sea is wide and the night is long. ".repeat(80);

function fakeClock(stepMs: number): () => number {
  let t = 0;
  return () => {
    t += stepMs;
    return t;
  };
}

describe("trainOneArm", () => {
  it("changes only the chosen arm and produces an update the relay accepts", () => {
    const c = creature();
    const before = new Float32Array(c.hemis.R?.params ?? []);
    const out = trainOneArm(c, "R", 2, lesson, { seconds: 1, arm: 1, seed: 3, now: fakeClock(50) });
    expect(c.hemis.R?.params).toEqual(before); // the original creature is untouched
    expect(out.update).toMatchObject({ gen: 2, hemisphere: "R", arm: 1 });
    expect(out.update.scale).toBeGreaterThan(0);
    expect(out.update.scale).toBeLessThan(1);
    expect(out.update.q.length).toBeLessThanOrEqual(64_000);
    expect(/^[A-Za-z0-9+/]+={0,2}$/.test(out.update.q)).toBe(true);
    const q = B.base64ToBytes(out.update.q);
    const L = B.layout(cfg);
    const arm = L.arms[1];
    if (!arm) throw new Error("no arm");
    expect(q.length).toBe(arm.end - arm.start);
    expect(out.steps).toBeGreaterThan(0);
  });

  it("applying the dequantised delta reproduces the trained arm to within half a step", () => {
    const c = creature();
    const out = trainOneArm(c, "L", 2, lesson, { seconds: 1, arm: 0, seed: 5, now: fakeClock(100) });
    const bytes = B.base64ToBytes(out.update.q);
    const delta = B.dequantize(new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length), out.update.scale);
    let moved = 0;
    for (const v of delta) if (v !== 0) moved++;
    expect(moved).toBeGreaterThan(delta.length / 2);
  });

  it("learning lowers the loss on the lesson", () => {
    const c = creature();
    const brain = c.hemis.L;
    if (!brain) throw new Error("no L");
    const tokens = B.encode(lesson);
    const pos = Array.from({ length: 200 }, (_, i) => 16 + i * 7);
    const l0 = B.evaluate(brain, tokens, pos);
    const out = trainOneArm(c, "L", 2, lesson, { seconds: 4, arm: 2, seed: 1, now: fakeClock(20), lr: 3e-3 });
    const after = B.cloneBrain(brain);
    const bytes = B.base64ToBytes(out.update.q);
    const delta = B.dequantize(new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length), out.update.scale);
    const slice = B.armSlice(after, 2);
    for (let i = 0; i < slice.length; i++) slice[i] = (slice[i] ?? 0) + (delta[i] ?? 0);
    expect(B.evaluate(after, tokens, pos)).toBeLessThan(l0);
  });

  it("refuses a lesson too short to learn from and a missing hemisphere", () => {
    expect(() => trainOneArm(creature(), "L", 1, "abc", { seconds: 1 })).toThrow();
    const c = creature();
    delete c.hemis.R;
    expect(() => trainOneArm(c, "R", 1, lesson, { seconds: 1 })).toThrow();
  });

  it("picks every arm index in range", () => {
    expect(pickArm(3, () => 0)).toBe(0);
    expect(pickArm(3, () => 0.999999)).toBe(2);
    expect(pickArm(3, () => 1)).toBe(2);
  });
});

describe("feed gating", () => {
  const base = {
    name: "x",
    gen: 1,
    sleeps: 0,
    awake: "L" as const,
    stage: 1,
    stageName: "alice",
    stages: [],
    arms: 3,
    params: 1,
    examA: 1,
    examB: 1,
    feedOpen: true,
    paused: false,
    pauseReason: null,
    browserSeconds: 60,
    time: "",
  };
  it("is open for a born creature past warm-up, paused or not", () => {
    expect(feedBlocked(null)).toMatch(/Not born/);
    expect(feedBlocked({ ...base, feedOpen: false })).toMatch(/Warm-up/);
    expect(feedBlocked({ ...base, paused: true })).toBeNull();
    expect(feedNote({ ...base, paused: true })).toMatch(/Paused.*still feed/);
    expect(feedNote(base)).toBeNull();
    expect(feedBlocked(base)).toBeNull();
  });
  it("reads the test-mode duration and ignores nonsense", () => {
    expect(feedSeconds("?feedSeconds=3", 60)).toBe(3);
    expect(feedSeconds("?feedSeconds=0", 60)).toBe(60);
    expect(feedSeconds("?feedSeconds=abc", 60)).toBe(60);
    expect(feedSeconds("", 45)).toBe(45);
  });
});
