import { describe, expect, it } from "vitest";
import type { LineageEvent } from "../../src/data";
import { describe as describeEvent, latestRows } from "../../src/lineage";

const ev = (o: Partial<LineageEvent>): LineageEvent => ({
  gen: 1,
  time: "",
  event: "evolved",
  stage: 1,
  stageName: "alice",
  arms: 3,
  fitness: null,
  report: { mean: 2.5, perStage: [] },
  parentFitness: 2.6,
  parentReport: 2.61,
  outcome: null,
  reason: null,
  sample: "The sea",
  merge: null,
  genomeExamB: null,
  ...o,
});

describe("lineage rows", () => {
  it("lists newest first and at most the limit", () => {
    const rows = latestRows(
      Array.from({ length: 50 }, (_, i) => ev({ gen: i + 1 })),
      40,
    );
    expect(rows.length).toBe(40);
    expect(rows[0]?.title).toContain("Generation 50");
    expect(rows[39]?.title).toContain("Generation 11");
  });
  it("names every kind of event", () => {
    expect(describeEvent(ev({ event: "grew" })).title).toContain("grew a new arm");
    expect(describeEvent(ev({ event: "stillborn" })).title).toContain("stillborn");
    expect(describeEvent(ev({ event: "sleep", outcome: "woke-kept" })).title).toContain("slept (woke-kept)");
    expect(describeEvent(ev({ event: "paused", reason: "exam-B-jump" })).detail).toContain("exam-B-jump");
    expect(describeEvent(ev({ event: "resumed" })).title).toContain("resumed");
    expect(describeEvent(ev({ event: "genome", genomeExamB: 2.61 })).detail).toContain("2.610 bits/char");
    const stage = describeEvent(ev({ event: "new-stage", stageName: "origin-of-species" }));
    expect(stage.sample).toBeNull();
    expect(stage.detail).toBe("moved on to origin-of-species");
  });
  it("passes markup through as plain text (rendering uses textContent)", () => {
    const x = "<img src=x onerror=alert(1)>";
    const row = describeEvent(ev({ stageName: x, sample: x }));
    expect(row.detail).toContain(x);
    expect(row.sample).toBe(x);
  });
  it("shows exam B before and after", () => {
    expect(describeEvent(ev({})).detail).toContain("2.610 → 2.500 bits/char");
  });
});
