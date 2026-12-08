// WebGPU arm kernels: one arm's forward pass (h = tanh(W1 x + b1), o = W2 h + b2) and its
// backward pass (gradients of W1, b1, W2, b2 from dO = gate weight x dLoss/dlogits), for a
// batch. armCompute uses the GPU when an adapter exists and falls back to the JS path.

export interface ArmShape {
  B: number; // batch
  C: number; // context features
  H: number; // hidden
  V: number; // vocabulary
}
export interface ArmWeights {
  W1: Float32Array; // [H][C]
  b1: Float32Array; // [H]
  W2: Float32Array; // [V][H]
  b2: Float32Array; // [V]
}
export interface ArmResult {
  h: Float32Array; // [B][H]
  o: Float32Array; // [B][V]
  gW1: Float32Array;
  gb1: Float32Array;
  gW2: Float32Array;
  gb2: Float32Array;
}

export function armJS(s: ArmShape, w: ArmWeights, X: Float32Array, dO: Float32Array): ArmResult {
  const { B, C, H, V } = s;
  const h = new Float32Array(B * H);
  const o = new Float32Array(B * V);
  for (let b = 0; b < B; b++) {
    for (let j = 0; j < H; j++) {
      let t = w.b1[j] ?? 0;
      for (let c = 0; c < C; c++) t += (w.W1[j * C + c] ?? 0) * (X[b * C + c] ?? 0);
      h[b * H + j] = Math.tanh(t);
    }
    for (let v = 0; v < V; v++) {
      let t = w.b2[v] ?? 0;
      for (let j = 0; j < H; j++) t += (w.W2[v * H + j] ?? 0) * (h[b * H + j] ?? 0);
      o[b * V + v] = t;
    }
  }
  const gW2 = new Float32Array(V * H);
  const gb2 = new Float32Array(V);
  const gW1 = new Float32Array(H * C);
  const gb1 = new Float32Array(H);
  const dh = new Float32Array(B * H);
  for (let b = 0; b < B; b++) {
    for (let v = 0; v < V; v++) {
      const d = dO[b * V + v] ?? 0;
      gb2[v] = (gb2[v] ?? 0) + d;
      for (let j = 0; j < H; j++) {
        gW2[v * H + j] = (gW2[v * H + j] ?? 0) + d * (h[b * H + j] ?? 0);
        dh[b * H + j] = (dh[b * H + j] ?? 0) + d * (w.W2[v * H + j] ?? 0);
      }
    }
    for (let j = 0; j < H; j++) {
      const hj = h[b * H + j] ?? 0;
      const d = (dh[b * H + j] ?? 0) * (1 - hj * hj);
      dh[b * H + j] = d;
      gb1[j] = (gb1[j] ?? 0) + d;
      for (let c = 0; c < C; c++) gW1[j * C + c] = (gW1[j * C + c] ?? 0) + d * (X[b * C + c] ?? 0);
    }
  }
  return { h, o, gW1, gb1, gW2, gb2 };
}

// Four packed storage buffers (WebGPU guarantees only 8 per shader stage):
//   P = W1 | b1 | W2 | b2,  I = X | dO,  T = h | o | dh,  G = gW1 | gb1 | gW2 | gb2
const WGSL = /* wgsl */ `
struct Dims { B: u32, C: u32, H: u32, V: u32 }
@group(0) @binding(0) var<uniform> d: Dims;
@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read> I: array<f32>;
@group(0) @binding(3) var<storage, read_write> T: array<f32>;
@group(0) @binding(4) var<storage, read_write> G: array<f32>;

fn W1(j: u32, c: u32) -> f32 { return P[j * d.C + c]; }
fn b1(j: u32) -> f32 { return P[d.H * d.C + j]; }
fn W2(v: u32, j: u32) -> f32 { return P[d.H * d.C + d.H + v * d.H + j]; }
fn b2(v: u32) -> f32 { return P[d.H * d.C + d.H + d.V * d.H + v]; }
fn X(b: u32, c: u32) -> f32 { return I[b * d.C + c]; }
fn dO(b: u32, v: u32) -> f32 { return I[d.B * d.C + b * d.V + v]; }
fn hOff() -> u32 { return 0u; }
fn oOff() -> u32 { return d.B * d.H; }
fn dhOff() -> u32 { return d.B * d.H + d.B * d.V; }

@compute @workgroup_size(64) fn hidden(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= d.B * d.H) { return; }
  let b = i / d.H; let j = i % d.H;
  var t = b1(j);
  for (var c = 0u; c < d.C; c++) { t += W1(j, c) * X(b, c); }
  T[hOff() + i] = tanh(t);
}
@compute @workgroup_size(64) fn logits(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= d.B * d.V) { return; }
  let b = i / d.V; let v = i % d.V;
  var t = b2(v);
  for (var j = 0u; j < d.H; j++) { t += W2(v, j) * T[hOff() + b * d.H + j]; }
  T[oOff() + i] = t;
}
@compute @workgroup_size(64) fn backHidden(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= d.B * d.H) { return; }
  let b = i / d.H; let j = i % d.H;
  var t = 0.0;
  for (var v = 0u; v < d.V; v++) { t += dO(b, v) * W2(v, j); }
  let hj = T[hOff() + i];
  T[dhOff() + i] = t * (1.0 - hj * hj);
}
@compute @workgroup_size(64) fn gradOut(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= d.V * d.H + d.V) { return; }
  let base = d.H * d.C + d.H;
  if (i < d.V * d.H) {
    let v = i / d.H; let j = i % d.H;
    var t = 0.0;
    for (var b = 0u; b < d.B; b++) { t += dO(b, v) * T[hOff() + b * d.H + j]; }
    G[base + i] = t;
  } else {
    let v = i - d.V * d.H;
    var t = 0.0;
    for (var b = 0u; b < d.B; b++) { t += dO(b, v); }
    G[base + d.V * d.H + v] = t;
  }
}
@compute @workgroup_size(64) fn gradIn(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; if (i >= d.H * d.C + d.H) { return; }
  if (i < d.H * d.C) {
    let j = i / d.C; let c = i % d.C;
    var t = 0.0;
    for (var b = 0u; b < d.B; b++) { t += T[dhOff() + b * d.H + j] * X(b, c); }
    G[i] = t;
  } else {
    let j = i - d.H * d.C;
    var t = 0.0;
    for (var b = 0u; b < d.B; b++) { t += T[dhOff() + b * d.H + j]; }
    G[d.H * d.C + j] = t;
  }
}`;

interface GpuLike {
  requestAdapter(): Promise<GPUAdapter | null>;
}

export async function getDevice(): Promise<GPUDevice | null> {
  const gpu = (navigator as Navigator & { gpu?: GpuLike }).gpu;
  if (!gpu) return null;
  try {
    const adapter = await gpu.requestAdapter();
    return adapter ? await adapter.requestDevice() : null;
  } catch {
    return null;
  }
}

const concat = (...parts: Float32Array[]) => {
  const out = new Float32Array(parts.reduce((t, p) => t + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
};

export async function armGPU(
  device: GPUDevice,
  s: ArmShape,
  w: ArmWeights,
  X: Float32Array,
  dO: Float32Array,
): Promise<ArmResult> {
  const { B, C, H, V } = s;
  device.pushErrorScope("validation");
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const input = (a: Float32Array) => {
    const buf = device.createBuffer({ size: Math.max(16, a.byteLength), usage: S });
    device.queue.writeBuffer(buf, 0, a);
    return buf;
  };
  const tLen = B * H + B * V + B * H;
  const gLen = H * C + H + V * H + V;
  const dims = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(dims, 0, new Uint32Array([B, C, H, V]));
  const bufs = [
    dims,
    input(concat(w.W1, w.b1, w.W2, w.b2)),
    input(concat(X, dO)),
    device.createBuffer({ size: tLen * 4, usage: S }),
    device.createBuffer({ size: gLen * 4, usage: S }),
  ];
  const types: GPUBufferBindingType[] = [
    "uniform",
    "read-only-storage",
    "read-only-storage",
    "storage",
    "storage",
  ];
  const module = device.createShaderModule({ code: WGSL });
  const layout = device.createBindGroupLayout({
    entries: types.map((type, i) => ({ binding: i, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
  });
  const group = device.createBindGroup({
    layout,
    entries: bufs.map((buffer, i) => ({ binding: i, resource: { buffer } })),
  });
  const pipeLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const enc = device.createCommandEncoder();
  for (const [entry, n] of [
    ["hidden", B * H],
    ["logits", B * V],
    ["backHidden", B * H],
    ["gradOut", V * H + V],
    ["gradIn", H * C + H],
  ] as const) {
    const pass = enc.beginComputePass();
    pass.setPipeline(
      device.createComputePipeline({ layout: pipeLayout, compute: { module, entryPoint: entry } }),
    );
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
  }
  const readT = device.createBuffer({
    size: tLen * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const readG = device.createBuffer({
    size: gLen * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const [, , , bufT, bufG] = bufs;
  if (!bufT || !bufG) throw new Error("buffer setup failed");
  enc.copyBufferToBuffer(bufT, 0, readT, 0, tLen * 4);
  enc.copyBufferToBuffer(bufG, 0, readG, 0, gLen * 4);
  device.queue.submit([enc.finish()]);
  const err = await device.popErrorScope();
  if (err) throw new Error(`WebGPU validation failed: ${err.message}`);
  await Promise.all([readT.mapAsync(GPUMapMode.READ), readG.mapAsync(GPUMapMode.READ)]);
  const t = new Float32Array(readT.getMappedRange().slice(0));
  const g = new Float32Array(readG.getMappedRange().slice(0));
  readT.unmap();
  readG.unmap();
  for (const b of [...bufs, readT, readG]) b.destroy();
  let o = 0;
  const cut = (src: Float32Array, n: number) => {
    const r = src.slice(o, o + n);
    o += n;
    return r;
  };
  const h = cut(t, B * H);
  const out = cut(t, B * V);
  o = 0;
  const gW1 = cut(g, H * C);
  const gb1 = cut(g, H);
  const gW2 = cut(g, V * H);
  const gb2 = cut(g, V);
  return { h, o: out, gW1, gb1, gW2, gb2 };
}

// GPU when available, JS otherwise.
export async function armCompute(
  s: ArmShape,
  w: ArmWeights,
  X: Float32Array,
  dO: Float32Array,
  device?: GPUDevice | null,
): Promise<{ result: ArmResult; path: "webgpu" | "js" }> {
  const dev = device === undefined ? await getDevice() : device;
  if (dev) {
    try {
      return { result: await armGPU(dev, s, w, X, dO), path: "webgpu" };
    } catch {
      /* fall back to the JS path */
    }
  }
  return { result: armJS(s, w, X, dO), path: "js" };
}

export function maxAbsDiff(a: ArmResult, b: ArmResult): number {
  let m = 0;
  for (const k of ["h", "o", "gW1", "gb1", "gW2", "gb2"] as const) {
    const x = a[k];
    const y = b[k];
    if (x.length !== y.length) return Number.POSITIVE_INFINITY;
    for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs((x[i] ?? 0) - (y[i] ?? 0)));
  }
  return m;
}

// Seeded fixtures in the shape of a real arm (C = 16 x 16 context features, H = 96, V = 96).
export function fixture(seed = 1, s: ArmShape = { B: 8, C: 256, H: 96, V: 96 }) {
  let a = seed >>> 0;
  const r = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
  const f = (n: number, k: number) => Float32Array.from({ length: n }, () => r() * k);
  return {
    shape: s,
    w: { W1: f(s.H * s.C, 0.1), b1: f(s.H, 0.1), W2: f(s.V * s.H, 0.2), b2: f(s.V, 0.1) },
    X: f(s.B * s.C, 1),
    dO: f(s.B * s.V, 0.02),
  };
}
