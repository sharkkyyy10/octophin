// Pure chart maths: nice axis ticks, linear scales and nearest-point lookup.

export interface Extent {
  min: number;
  max: number;
}

export function extent(values: number[]): Extent | null {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (min === Number.POSITIVE_INFINITY) return null;
  if (min === max) {
    const pad = Math.abs(min) * 0.1 || 0.5;
    return { min: min - pad, max: max + pad };
  }
  return { min, max };
}

function niceStep(raw: number): number {
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}

// Round, evenly spaced ticks covering [min, max], about `count` of them.
export function niceTicks(
  min: number,
  max: number,
  count = 5,
): { ticks: number[]; min: number; max: number } {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { ticks: [], min: 0, max: 1 };
  if (min > max) [min, max] = [max, min];
  if (min === max) {
    min -= 0.5;
    max += 0.5;
  }
  const step = niceStep((max - min) / Math.max(1, count));
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  const ticks: number[] = [];
  for (let i = 0; lo + i * step <= hi + step * 1e-9 && i < 100; i++)
    ticks.push(+(lo + i * step).toPrecision(12));
  return { ticks, min: lo, max: hi };
}

export function linear(domain: [number, number], range: [number, number]): (v: number) => number {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  return (v) => r0 + ((v - d0) / span) * (r1 - r0);
}

// Index of the point whose x is closest to `x`, or -1 for no points.
export function nearestIndex(xs: number[], x: number): number {
  let best = -1;
  let dist = Number.POSITIVE_INFINITY;
  for (let i = 0; i < xs.length; i++) {
    const d = Math.abs((xs[i] ?? Number.NaN) - x);
    if (d < dist) {
      dist = d;
      best = i;
    }
  }
  return best;
}

// Formats a tick; with `step`, uses just enough decimals that neighbouring ticks differ.
export function formatTick(v: number, step?: number): string {
  if (Math.abs(v) >= 1000) return Math.round(v).toLocaleString("en-US");
  if (step && step > 0) {
    const decimals = Math.min(
      10,
      Math.max(
        0,
        Math.ceil(-Math.log10(step) - 1e-9) +
          (/[1-9]/.test(String(step / 10 ** Math.floor(Math.log10(step))).slice(2)) ? 1 : 0),
      ),
    );
    return String(+v.toFixed(decimals));
  }
  return Number.isInteger(v) ? String(v) : String(+v.toFixed(2));
}
