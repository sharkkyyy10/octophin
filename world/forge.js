// forge.js — ten more maths, physics and chemistry families with exact whole-number answers.
// Physics quantities are built so every division is exact; molar masses use the science table.
import { MASS } from './science.js';

export const FORGE = ['lcm', 'spf', 'digits', 'binary', 'density', 'power', 'pressure', 'moles', 'percent', 'average'];
export const FORGE_MAX = Object.fromEntries(FORGE.map((f) => [f, 4]));
const MOLECULES = ['H2O', 'CO2', 'NaCl', 'CH4', 'O2', 'NH3', 'HCl', 'CaO', 'MgO', 'H2S'];
const molar = (m) => [...m.matchAll(/([A-Z][a-z]?)(\d*)/g)].reduce((s, x) => s + MASS[x[1]] * (x[2] ? Number(x[2]) : 1), 0);

const int = (rand, lo, hi) => lo + Math.floor(rand() * (hi - lo + 1)); // inclusive
const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));

const MAKERS = {
  lcm: (s, r) => { const x = int(r, 1, 10 ** s), y = int(r, 1, 10 ** s); return { q: [x, y], a: (x / gcd(x, y)) * y }; },
  spf: (s, r) => { // odd numbers three times in four, so "2" is not the answer half the time
    const hi = 10 ** (s + 1), n = r() < 0.75 ? 2 * int(r, 1, (hi - 1) / 2) + 1 : 2 * int(r, 1, hi / 2);
    let d = 2; while (d * d <= n && n % d !== 0) d++; return { q: [n], a: d * d > n ? n : d }; },
  digits: (s, r) => {
    const len = int(r, 1, 2 * s + 1);
    let n = String(int(r, len > 1 ? 1 : 0, 9));
    for (let i = 1; i < len; i++) n += String(int(r, 0, 9));
    return { q: [n], a: [...n].reduce((t, c) => t + Number(c), 0) };
  },
  binary: (s, r) => { const n = int(r, 0, 2 ** (4 * s) - 1); return { q: [n], a: n.toString(2) }; },
  density: (s, r) => { const V = int(r, 1, 5 * s), rho = int(r, 1, 10 ** s); return { q: [V * rho, V], a: rho }; },
  power: (s, r) => { const V = int(r, 1, 10 ** s), I = int(r, 1, 10 ** s); return { q: [V, I], a: V * I }; },
  pressure: (s, r) => { const A = int(r, 1, 5 * s), p = int(r, 1, 10 ** s); return { q: [A * p, A], a: p }; },
  moles: (s, r) => { const m = MOLECULES[int(r, 0, MOLECULES.length - 1)], k = int(r, 1, 5 * s); return { q: [m, molar(m) * k], a: k }; },
  percent: (s, r) => { const p = int(r, 0, 100), unit = 100 / gcd(p, 100), n = unit * int(r, 1, Math.max(1, Math.floor(10 ** (s + 1) / unit))); return { q: [p, n], a: (p * n) / 100 }; },
  average: (s, r) => {
    const count = s + 1, xs = Array.from({ length: count }, () => int(r, 0, 10 ** s));
    const extra = xs.reduce((t, x) => t + x, 0) % count;
    xs[count - 1] = xs[count - 1] >= extra ? xs[count - 1] - extra : xs[count - 1] + (count - extra); // make the sum divide by the count
    return { q: xs, a: xs.reduce((t, x) => t + x, 0) / count };
  },
};

export function makeForge(family, size, rand) {
  const make = MAKERS[family];
  if (!make || !FORGE.includes(family)) throw new Error('unknown forge task');
  const s = Math.max(1, Math.min(4, Math.floor(Number(size)) || 1));
  const t = make(s, rand);
  return { q: `${family} ${t.q.join(' ')}=`, a: String(t.a) };
}
