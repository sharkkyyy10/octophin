import { describe, expect, it } from "vitest";
import { eventX, type LineageEvent, parseGates, parseLineage, parseStatus } from "../../src/data";

const valid = {
  name: "Octophin",
  gen: 3,
  sleeps: 1,
  awake: "R",
  stage: 1,
  stageName: "alice",
  arms: 4,
  params: 1000,
  examA: 2.5,
  examB: 2.6,
  feedOpen: true,
  browserSeconds: 60,
  time: "x",
  stages: [{ name: "seed", warmup: true }],
};

describe("parseStatus", () => {
  it("refuses anything that is not a well-formed status", () => {
    for (const bad of [
      null,
      [],
      "x",
      3,
      { ...valid, gen: undefined },
      { ...valid, gen: -1 },
      { ...valid, arms: 1.5 },
      { ...valid, awake: "X" },
    ]) {
      expect(parseStatus(bad)).toBeNull();
    }
  });
  it("parses a valid status and fills safe defaults", () => {
    const s = parseStatus(valid);
    expect(s).toMatchObject({
      gen: 3,
      sleeps: 1,
      awake: "R",
      stageName: "alice",
      arms: 4,
      examA: 2.5,
      feedOpen: true,
      paused: false,
      pauseReason: null,
    });
    expect(s?.stages).toEqual([{ name: "seed", warmup: true }]);
  });
  it("drops bad numbers, clamps the feed length and cuts long strings", () => {
    const s = parseStatus({
      ...valid,
      examA: "oops",
      browserSeconds: 99999,
      stageName: "a".repeat(500),
      paused: true,
      pauseReason: "exam-B-jump",
    });
    expect(s?.examA).toBeNull();
    expect(s?.browserSeconds).toBe(600);
    expect(s?.stageName.length).toBe(60);
    expect(s?.paused).toBe(true);
    expect(s?.pauseReason).toBe("exam-B-jump");
  });
});

describe("parseLineage", () => {
  it("returns nothing for garbage and skips unknown or broken events", () => {
    expect(parseLineage(null)).toEqual([]);
    expect(parseLineage({ events: "x" })).toEqual([]);
    const out = parseLineage({
      events: [
        { gen: 1, event: "teleported" },
        { event: "grew" },
        7,
        { gen: 2, event: "grew", stageName: "alice" },
      ],
    });
    expect(out.map((e) => e.gen)).toEqual([2]);
  });
  it("keeps outcomes and reasons, and summarises browser merges", () => {
    const [sleep, merged, quiet, paused] = parseLineage({
      events: [
        { gen: 4, event: "sleep", outcome: "woke-swapped" },
        {
          gen: 5,
          event: "evolved",
          browserMerge: { received: 3, arms: { 0: { accepted: true }, 1: { accepted: false } } },
        },
        { gen: 6, event: "evolved", browserMerge: { received: 0 } },
        { gen: 7, event: "paused", reason: "url-in-sample" },
      ],
    });
    expect(sleep?.outcome).toBe("woke-swapped");
    expect(merged?.merge).toBe("3 browser updates, 1 arm merged");
    expect(quiet?.merge).toBeNull();
    const [why] = parseLineage({
      events: [
        {
          gen: 8,
          event: "stillborn",
          browserMerge: {
            received: 2,
            rejected: { stale: 1 },
            arms: { 0: { accepted: false, reason: "no-gain" } },
          },
        },
      ],
    });
    expect(why?.merge).toBe("2 browser updates, 0 arms merged (no-gain, stale)");
    expect(paused?.reason).toBe("url-in-sample");
  });
  it("places nights half way between generations", () => {
    const [day, night] = parseLineage({
      events: [
        { gen: 4, event: "evolved" },
        { gen: 4, event: "sleep" },
      ],
    }) as LineageEvent[];
    expect(day && eventX(day)).toBe(4);
    expect(night && eventX(night)).toBe(4.5);
  });
});

describe("parseGates", () => {
  it("maps unknown statuses to pending and keeps measurements", () => {
    const g = parseGates({
      gates: [
        { phase: 1, name: "x", status: "wonderful", latest: 3 },
        { phase: 2, status: "fail", latest: "12%" },
      ],
    });
    expect(g.map((x) => x.status)).toEqual(["pending", "fail"]);
    expect(g[0]?.latest).toBe(3);
    expect(parseGates({})).toEqual([]);
  });
});
