import { describe, expect, it } from "vitest";
import * as B from "../../../brain/brain.js";
import { armCompute, armJS, fixture, maxAbsDiff } from "../../src/gpu";

describe("arm kernels, JS path", () => {
  it("matches the brain's own arm maths (forward)", () => {
    const cfg = { V: 96, n: 4, d: 4, H: 8, A: 1 };
    const brain = B.createBrain(cfg, 3);
    const L = B.layout(cfg);
    const S = B.makeScratch(cfg);
    const tokens = B.encode("the octopus sleeps");
    B.forwardInto(brain, L, tokens, 8, S);
    const arm = L.arms[0];
    if (!arm) throw new Error("no arm");
    const P = brain.params;
    const w = {
      W1: P.slice(arm.W1, arm.b1),
      b1: P.slice(arm.b1, arm.W2),
      W2: P.slice(arm.W2, arm.b2),
      b2: P.slice(arm.b2, arm.end),
    };
    const r = armJS({ B: 1, C: L.C, H: cfg.H, V: cfg.V }, w, S.x.slice(), new Float32Array(cfg.V));
    for (let j = 0; j < cfg.H; j++) expect(Math.abs((r.h[j] ?? 0) - (S.h[j] ?? 0))).toBeLessThan(1e-6);
    for (let v = 0; v < cfg.V; v++) expect(Math.abs((r.o[v] ?? 0) - (S.o[v] ?? 0))).toBeLessThan(1e-5);
  });

  it("has exact gradients (finite differences on a scalar loss sum(dO * o))", () => {
    const f = fixture(4, { B: 2, C: 6, H: 5, V: 4 });
    const loss = () => {
      const r = armJS(f.shape, f.w, f.X, f.dO);
      return r.o.reduce((t, v, i) => t + v * (f.dO[i] ?? 0), 0);
    };
    const g = armJS(f.shape, f.w, f.X, f.dO);
    for (const [name, grad] of [
      ["W1", g.gW1],
      ["b1", g.gb1],
      ["W2", g.gW2],
      ["b2", g.gb2],
    ] as const) {
      const p = f.w[name];
      for (const i of [0, 1, p.length - 1]) {
        const old = p[i] ?? 0;
        p[i] = old + 1e-2;
        const up = loss();
        p[i] = old - 1e-2;
        const dn = loss();
        p[i] = old;
        expect(Math.abs((up - dn) / 2e-2 - (grad[i] ?? 0))).toBeLessThan(1e-4);
      }
    }
  });

  it("falls back to JS when there is no GPU", async () => {
    const f = fixture(2);
    const { result, path } = await armCompute(f.shape, f.w, f.X, f.dO, null);
    expect(path).toBe("js");
    expect(maxAbsDiff(result, armJS(f.shape, f.w, f.X, f.dO))).toBe(0);
  });
});
