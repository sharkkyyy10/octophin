// science.js — maths, physics and chemistry tasks with exact answers. Physics uses whole-number
// quantities built so every answer is an integer; chemistry uses integer atomic masses.
export const SCIENCE = ['gcd', 'mod', 'prime', 'pow', 'solve', 'velocity', 'distance', 'current', 'force', 'energy', 'atoms', 'mass'];
export const SCIENCE_MAX = Object.fromEntries(SCIENCE.map((f) => [f, 4]));
export const MASS = { H: 1, C: 12, N: 14, O: 16, Na: 23, Mg: 24, Al: 27, S: 32, Cl: 35, K: 39, Ca: 40, Fe: 56 };
const ELEMENTS = Object.keys(MASS);

const int = (rand, lo, hi) => lo + Math.floor(rand() * (hi - lo + 1)); // inclusive
const pick = (rand, xs) => xs[Math.floor(rand() * xs.length)];
const isPrime = (n) => { if (n < 2) return false; for (let d = 2; d * d <= n; d++) if (n % d === 0) return false; return true; };
const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));

function formula(size, rand) {
  let out = '';
  const atom = (lo, hi) => { const n = int(rand, lo, hi); return pick(rand, ELEMENTS) + (n > 1 ? n : ''); };
  for (let g = 0; g < size; g++) out += rand() < 0.3 ? `(${atom(1, 3)}${atom(1, 3)})${int(rand, 2, 3)}` : atom(1, 4);
  return out;
}
function countAtoms(f) {
  const out = {};
  const re = /\(([^()]*)\)(\d*)|([A-Z][a-z]?)(\d*)/g;
  let m;
  while ((m = re.exec(f))) {
    if (m[1] !== undefined) { const k = m[2] ? Number(m[2]) : 1; for (const [el, n] of Object.entries(countAtoms(m[1]))) out[el] = (out[el] || 0) + n * k; }
    else out[m[3]] = (out[m[3]] || 0) + (m[4] ? Number(m[4]) : 1);
  }
  return out;
}

const MAKERS = {
  gcd: (s, r) => { const g = int(r, 1, 10 ** Math.ceil(s / 2)), x = int(r, 1, 10 ** s), y = int(r, 1, 10 ** s); return { q: [g * x, g * y], a: gcd(g * x, g * y) }; },
  mod: (s, r) => { const x = int(r, 0, 10 ** (s + 1)), y = int(r, 2, 10 ** s + 1); return { q: [x, y], a: x % y }; },
  prime: (s, r) => {
    const hi = 10 ** (s + 1);
    let n = int(r, 2, hi);
    if (r() < 0.5) { let tries = 0; while (!isPrime(n) && tries++ < 1000) n = int(r, 2, hi); } // about half are prime
    return { q: [n], a: isPrime(n) ? 'yes' : 'no' };
  },
  pow: (s, r) => { const b = int(r, 2, 3 * s + 2), e = int(r, 0, s + 1); return { q: [b, e], a: b ** e }; },
  solve: (s, r) => {
    const span = 10 ** s, x = int(r, -span, span);
    let k = int(r, 1, 9 * s); if (r() < 0.5) k = -k;
    const b = int(r, -span, span);
    return { q: [k, b, k * x + b], a: x };
  },
  velocity: (s, r) => { const u = int(r, 0, 10 * s), a = int(r, 0, 5 * s), t = int(r, 0, 5 * s); return { q: [u, a, t], a: u + a * t }; },
  distance: (s, r) => { const u = int(r, 0, 10 * s), a = 2 * int(r, 0, 5 * s), t = int(r, 0, 5 * s); return { q: [u, a, t], a: u * t + (a * t * t) / 2 }; },
  current: (s, r) => { const i = int(r, 1, 5 * s), R = int(r, 1, 5 * s); return { q: [i * R, R], a: i }; },
  force: (s, r) => { const m = int(r, 1, 10 * s), a = int(r, 1, 10 * s); return { q: [m, a], a: m * a }; },
  energy: (s, r) => { const m = 2 * int(r, 1, 5 * s), v = int(r, 1, 5 * s); return { q: [m, v], a: (m * v * v) / 2 }; },
  atoms: (s, r) => {
    const f = formula(s, r), c = countAtoms(f);
    const el = r() < 0.7 ? pick(r, Object.keys(c)) : pick(r, ELEMENTS);
    return { q: [el, f], a: c[el] || 0 };
  },
  mass: (s, r) => { const f = formula(s, r); return { q: [f], a: Object.entries(countAtoms(f)).reduce((t, [el, k]) => t + MASS[el] * k, 0) }; },
};

export function makeScience(family, size, rand) { return makeAt(family, size, rand, SCIENCE_MAX[family]); }
// sizes past the practised range (up to 8), for tests of generalisation to longer problems
export const SCIENCE_LARGEST = 8;
export function makeScienceLarger(family, size, rand) { return makeAt(family, size, rand, SCIENCE_LARGEST); }
// sizes past the sealed test (9-16), only for families whose numbers stay small enough to be
// exact; no training or decision uses these, they measure how far a creature carries a rule
export const BEYOND = ['velocity', 'distance', 'current', 'force', 'energy', 'atoms', 'mass'];
export const SCIENCE_BEYOND = 16;
export function makeScienceBeyond(family, size, rand) {
  if (!BEYOND.includes(family)) throw new Error('no beyond sizes for this family');
  return makeAt(family, size, rand, SCIENCE_BEYOND);
}
function makeAt(family, size, rand, max) {
  const make = MAKERS[family];
  if (!make || !SCIENCE.includes(family)) throw new Error('unknown science task');
  const s = Math.max(1, Math.min(max, Math.floor(Number(size)) || 1));
  const t = make(s, rand);
  return { q: `${family} ${t.q.join(' ')}=`, a: String(t.a) };
}
