// WebGPU self-check page: runs the arm kernels on fixtures and compares them with the JS path.
import "./style.css";
import { type ArmResult, armGPU, armJS, fixture, getDevice, maxAbsDiff } from "./gpu";

const out = document.getElementById("result");
async function run(): Promise<void> {
  if (!out) return;
  const device = await getDevice();
  if (!device) {
    out.textContent = "No WebGPU adapter in this browser: the creature trains on the JavaScript path.";
    document.body.dataset.result = "no-adapter";
    return;
  }
  let worst = 0;
  const parts: Record<string, number> = {};
  for (const seed of [1, 2, 3]) {
    const f = fixture(seed);
    const gpu = await armGPU(device, f.shape, f.w, f.X, f.dO);
    const js = armJS(f.shape, f.w, f.X, f.dO);
    worst = Math.max(worst, maxAbsDiff(gpu, js));
    for (const k of ["h", "o", "gW1", "gb1", "gW2", "gb2"] as const) {
      const only = (r: ArmResult): ArmResult => ({
        ...r,
        h: k === "h" ? r.h : new Float32Array(r.h.length),
        o: k === "o" ? r.o : new Float32Array(r.o.length),
        gW1: k === "gW1" ? r.gW1 : new Float32Array(r.gW1.length),
        gb1: k === "gb1" ? r.gb1 : new Float32Array(r.gb1.length),
        gW2: k === "gW2" ? r.gW2 : new Float32Array(r.gW2.length),
        gb2: k === "gb2" ? r.gb2 : new Float32Array(r.gb2.length),
      });
      parts[k] = Math.max(parts[k] ?? 0, maxAbsDiff(only(gpu), only(js)));
    }
  }
  document.body.dataset.parts = JSON.stringify(parts);
  out.textContent = `WebGPU and JavaScript arm kernels agree to within ${worst.toExponential(2)} (forward and backward, three fixtures).`;
  document.body.dataset.result = worst <= 1e-4 ? "match" : "mismatch";
  document.body.dataset.diff = String(worst);
}
void run();
