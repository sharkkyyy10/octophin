import { describe, expect, it } from "vitest";
import { extent, formatTick, linear, nearestIndex, niceTicks } from "../../src/scale";

const roundStep = (s: number) => {
  const p = 10 ** Math.floor(Math.log10(s));
  return [1, 2, 2.5, 5, 10].some((f) => Math.abs(s / p - f) < 1e-9);
};

describe("extent", () => {
  it("ignores non-finite values and widens a single value", () => {
    expect(extent([3, Number.NaN, 1, Number.POSITIVE_INFINITY, 2])).toEqual({ min: 1, max: 3 });
    expect(extent([Number.NaN])).toBeNull();
    expect(extent([])).toBeNull();
    expect(extent([4])).toEqual({ min: 3.6, max: 4.4 });
    expect(extent([0])).toEqual({ min: -0.5, max: 0.5 });
  });
});

describe("niceTicks", () => {
  it("covers the range with evenly spaced round ticks", () => {
    const t = niceTicks(0.13, 4.87, 5);
    expect(t.ticks[0]).toBeLessThanOrEqual(0.13);
    expect(t.ticks.at(-1)).toBeGreaterThanOrEqual(4.87);
    const step = (t.ticks[1] ?? 0) - (t.ticks[0] ?? 0);
    expect(roundStep(step)).toBe(true);
    for (let i = 1; i < t.ticks.length; i++)
      expect((t.ticks[i] ?? 0) - (t.ticks[i - 1] ?? 0)).toBeCloseTo(step, 9);
  });
  it("swaps reversed input and survives a zero-width range", () => {
    expect(niceTicks(4.87, 0.13, 5)).toEqual(niceTicks(0.13, 4.87, 5));
    expect(niceTicks(10, 10, 5).ticks.length).toBeGreaterThanOrEqual(2);
    expect(niceTicks(Number.NaN, 1).ticks).toEqual([]);
  });
});

describe("linear, nearestIndex, formatTick", () => {
  it("maps domains to ranges, reversed y axes included", () => {
    expect(linear([0, 10], [100, 200])(5)).toBe(150);
    expect(linear([0, 4], [300, 0])(1)).toBe(225);
    expect(linear([2, 2], [0, 10])(2)).toBe(0);
  });
  it("finds the nearest point", () => {
    expect(nearestIndex([], 3)).toBe(-1);
    expect(nearestIndex([1, 2, 2.5, 7], 2.4)).toBe(2);
  });
  it("formats ticks compactly", () => {
    expect(formatTick(1234.6)).toBe("1,235");
    expect(formatTick(2)).toBe("2");
    expect(formatTick(2.345)).toBe("2.35");
    // small ranges keep neighbouring ticks distinct
    const t = niceTicks(0.004, 0.0062, 4);
    const step = (t.ticks[1] ?? 0) - (t.ticks[0] ?? 0);
    const labels = t.ticks.map((v) => formatTick(v, step));
    expect(new Set(labels).size).toBe(labels.length);
    expect(formatTick(2.5, 0.5)).toBe("2.5");
    expect(formatTick(0.0025, 0.0025)).toBe("0.0025");
  });
});
