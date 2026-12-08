// Canvas 2D line charts with labelled axes, units, markers and a hover readout.
import { extent, formatTick, linear, nearestIndex, niceTicks } from "./scale";

export interface Series {
  label: string;
  color: string;
  xs: number[];
  ys: number[];
  dash?: number[];
}

export interface Marker {
  x: number;
  label: string;
  color: string;
  shape: "line" | "dot" | "ring" | "cross";
}

export interface ChartSpec {
  xLabel: string;
  yLabel: string;
  series: Series[];
  markers?: Marker[];
}

const INK = "#D8E9FF";
const MUTED = "#9DB4D1";
const LINE = "#18304D";
const PAD = { l: 84, r: 16, t: 16, b: 48 };

// Generations are whole numbers (nights sit at .5): start on a whole generation, span at least 2.
function generationExtent(e: { min: number; max: number } | null): { min: number; max: number } {
  if (!e) return { min: 0, max: 2 };
  const min = Math.floor(e.min);
  return { min, max: Math.max(Math.ceil(e.max), min + 2) };
}

export interface ChartHandle {
  draw(spec: ChartSpec): void;
}

export function makeChart(canvas: HTMLCanvasElement, readout: HTMLElement): ChartHandle {
  let spec: ChartSpec | null = null;
  let hover: number | null = null;

  const render = () => {
    const ctx = canvas.getContext("2d");
    if (!ctx || !spec) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 600;
    const h = canvas.clientHeight || 280;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const allX = spec.series.flatMap((s) => s.xs).concat((spec.markers ?? []).map((m) => m.x));
    const allY = spec.series.flatMap((s) => s.ys);
    const ex = generationExtent(extent(allX));
    const ey = extent(allY) ?? { min: 0, max: 1 };
    const tx = niceTicks(
      ex.min,
      ex.max,
      Math.max(2, Math.min(Math.floor((w - PAD.l) / 90), (ex.max - ex.min) * 2)),
    );
    const ty = niceTicks(ey.min, ey.max, 5);
    const sx = linear([tx.min, tx.max], [PAD.l, w - PAD.r]);
    const sy = linear([ty.min, ty.max], [h - PAD.b, PAD.t]);

    ctx.font = "12px 'IBM Plex Mono', monospace";
    ctx.lineWidth = 1;
    ctx.strokeStyle = LINE;
    ctx.fillStyle = MUTED;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of ty.ticks) {
      const y = sy(t);
      ctx.beginPath();
      ctx.moveTo(PAD.l, y);
      ctx.lineTo(w - PAD.r, y);
      ctx.stroke();
      ctx.fillText(formatTick(t, (ty.ticks[1] ?? 1) - (ty.ticks[0] ?? 0)), PAD.l - 8, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of tx.ticks)
      ctx.fillText(formatTick(t, (tx.ticks[1] ?? 1) - (tx.ticks[0] ?? 0)), sx(t), h - PAD.b + 8);
    ctx.fillStyle = INK;
    ctx.fillText(spec.xLabel, PAD.l + (w - PAD.l - PAD.r) / 2, h - 18);
    ctx.save();
    ctx.translate(14, PAD.t + (h - PAD.t - PAD.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "middle";
    ctx.fillText(spec.yLabel, 0, 0);
    ctx.restore();

    for (const m of spec.markers ?? []) {
      const x = sx(m.x);
      ctx.strokeStyle = m.color;
      ctx.fillStyle = m.color;
      if (m.shape === "line") {
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x, PAD.t);
        ctx.lineTo(x, h - PAD.b);
        ctx.stroke();
        ctx.setLineDash([]);
      } else {
        const y = PAD.t + 6;
        ctx.beginPath();
        if (m.shape === "dot") ctx.arc(x, y, 3.5, 0, Math.PI * 2);
        if (m.shape === "ring") ctx.arc(x, y, 4, 0, Math.PI * 2);
        if (m.shape === "cross") {
          ctx.moveTo(x - 4, y - 4);
          ctx.lineTo(x + 4, y + 4);
          ctx.moveTo(x + 4, y - 4);
          ctx.lineTo(x - 4, y + 4);
        }
        if (m.shape === "dot") ctx.fill();
        else ctx.stroke();
      }
    }

    for (const s of spec.series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.setLineDash(s.dash ?? []);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.xs.length; i++) {
        const xv = s.xs[i] ?? Number.NaN;
        const yv = s.ys[i] ?? Number.NaN;
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
          started = false;
          continue;
        }
        if (!started) ctx.moveTo(sx(xv), sy(yv));
        else ctx.lineTo(sx(xv), sy(yv));
        started = true;
      }
      ctx.stroke();
      ctx.setLineDash([]);
      if (s.xs.length === 1) {
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(sx(s.xs[0] ?? 0), sy(s.ys[0] ?? 0), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (hover !== null) {
      const x = sx(hover);
      ctx.strokeStyle = MUTED;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, PAD.t);
      ctx.lineTo(x, h - PAD.b);
      ctx.stroke();
    }
    canvas.dataset.drawn = String(spec.series.reduce((t, s) => t + s.xs.length, 0));
    canvas.dataset.xMin = String(tx.min);
    canvas.dataset.xMax = String(tx.max);
  };

  const describeAt = (x: number) => {
    if (!spec) return;
    const parts: string[] = [];
    for (const s of spec.series) {
      const i = nearestIndex(s.xs, x);
      if (i < 0) continue;
      const y = s.ys[i];
      if (typeof y === "number" && Number.isFinite(y)) parts.push(`${s.label} ${y.toFixed(3)}`);
    }
    const xs = spec.series.flatMap((s) => s.xs);
    const near = xs[nearestIndex(xs, x)];
    hover = typeof near === "number" ? near : null;
    readout.textContent = hover === null ? "" : `${spec.xLabel} ${formatTick(hover)}: ${parts.join(" · ")}`;
    render();
  };

  canvas.addEventListener("pointermove", (ev) => {
    if (!spec) return;
    const rect = canvas.getBoundingClientRect();
    const w = rect.width;
    const allX = spec.series.flatMap((s) => s.xs).concat((spec.markers ?? []).map((m) => m.x));
    if (!extent(allX)) return;
    const ex = generationExtent(extent(allX));
    const tx = niceTicks(
      ex.min,
      ex.max,
      Math.max(2, Math.min(Math.floor((w - PAD.l) / 90), (ex.max - ex.min) * 2)),
    );
    const toData = linear([PAD.l, w - PAD.r], [tx.min, tx.max]);
    describeAt(toData(ev.clientX - rect.left));
  });
  canvas.addEventListener("pointerleave", () => {
    hover = null;
    readout.textContent = "";
    render();
  });
  canvas.addEventListener("keydown", (ev) => {
    if (!spec || (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight")) return;
    const xs = [...new Set(spec.series.flatMap((s) => s.xs))].sort((a, b) => a - b);
    if (xs.length === 0) return;
    let i = hover === null ? xs.length - 1 : xs.indexOf(hover) + (ev.key === "ArrowRight" ? 1 : -1);
    i = Math.max(0, Math.min(xs.length - 1, i));
    ev.preventDefault();
    describeAt(xs[i] ?? 0);
  });
  new ResizeObserver(() => render()).observe(canvas);

  return {
    draw(next) {
      spec = next;
      render();
    },
  };
}
