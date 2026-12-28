// frontier.js — particle physics, field theory and higher maths with exact answers: hadron charges
// from quarks, conservation laws in decays, dimensional analysis, gauge-group dimensions (the number
// of force carriers), spin states, E = mc^2, determinants, complex products, and derivatives and
// definite integrals of polynomials written in a canonical form.
export const FRONTIER = ['charge', 'decay', 'dim', 'adjoint', 'spin', 'mc2', 'det', 'cmul', 'deriv', 'integ'];
export const FRONTIER_MAX = Object.fromEntries(FRONTIER.map((f) => [f, 4]));
// [electric charge, baryon number, lepton number]
export const PARTICLES = {
  p: [1, 1, 0], n: [0, 1, 0], 'p~': [-1, -1, 0], L: [0, 1, 0], 'e-': [-1, 0, 1], 'e+': [1, 0, -1], v: [0, 0, 1], 'v~': [0, 0, -1],
  'mu-': [-1, 0, 1], 'mu+': [1, 0, -1], g: [0, 0, 0], 'pi+': [1, 0, 0], 'pi-': [-1, 0, 0], pi0: [0, 0, 0],
};
const NAMES = Object.keys(PARTICLES);
const UNITS = { kg: [1, 0, 0], m: [0, 1, 0], s: [0, 0, 1], N: [1, 1, -2], J: [1, 2, -2], W: [1, 2, -3], Pa: [1, -1, -2], Hz: [0, 0, -1] };
const UNIT_NAMES = Object.keys(UNITS);
const QUARK3 = { u: 2, c: 2, t: 2, d: -1, s: -1, b: -1 };
const QUARKS = Object.keys(QUARK3);

const int = (rand, lo, hi) => lo + Math.floor(rand() * (hi - lo + 1)); // inclusive
const pick = (rand, xs) => xs[Math.floor(rand() * xs.length)];
const nonzero = (rand, lim) => { const v = int(rand, 1, lim); return rand() < 0.5 ? -v : v; };

// canonical polynomial: [[power, coefficient], ...] in descending powers, no zero coefficients
export function formatPoly(terms) {
  const ts = terms.filter(([, k]) => k !== 0).sort((x, y) => y[0] - x[0]);
  if (!ts.length) return '0';
  return ts.map(([p, k], i) => {
    const c = Math.abs(k), body = p === 0 ? String(c) : `${c === 1 ? '' : c}x${p > 1 ? `^${p}` : ''}`;
    return (k < 0 ? '-' : i === 0 ? '' : '+') + body;
  }).join('');
}

function charge3(h) { return [...h].reduce((s, ch) => s + (ch === ch.toLowerCase() ? QUARK3[ch] : -QUARK3[ch.toLowerCase()]), 0); }
function hadron(rand) {
  if (rand() < 0.5) { const m = [pick(rand, QUARKS), pick(rand, QUARKS).toUpperCase()]; return rand() < 0.5 ? m.join('') : m.reverse().join(''); }
  const anti = rand() < 0.3, b = [0, 1, 2].map(() => pick(rand, QUARKS)).join('');
  return anti ? b.toUpperCase() : b;
}
const totals = (xs) => xs.reduce((s, x) => s.map((v, i) => v + PARTICLES[x][i]), [0, 0, 0]);
const same = (a, b) => a.every((v, i) => v === b[i]);

const MAKERS = {
  charge: (s, r) => { const hs = Array.from({ length: s }, () => hadron(r)); return { body: hs.join('+'), a: hs.reduce((t, h) => t + charge3(h), 0) / 3 }; },
  decay: (s, r) => {
    const want = r() < 0.5;
    for (let tries = 0; tries < 200; tries++) {
      const parts = Array.from({ length: int(r, 2, s + 1) }, () => pick(r, NAMES)), t = totals(parts);
      const matches = NAMES.filter((x) => same(PARTICLES[x], t));
      if (want && !matches.length) continue;
      const parent = want ? pick(r, matches) : pick(r, NAMES);
      return { body: `${parent}>${parts.join(' ')}`, a: same(PARTICLES[parent], t) ? 'yes' : 'no' };
    }
    const parts = ['p', 'e-', 'v~'];
    return { body: `n>${parts.join(' ')}`, a: 'yes' }; // beta decay, if no conserving draw was found
  },
  dim: (s, r) => {
    const e = [0, 0, 0];
    let body = '';
    for (let i = 0; i <= s; i++) {
      const u = pick(r, UNIT_NAMES), div = i > 0 && r() < 0.4, pw = r() < 0.3 ? int(r, 2, 3) : 1;
      body += (i === 0 ? '' : div ? '/' : '*') + u + (pw > 1 ? `^${pw}` : '');
      UNITS[u].forEach((v, j) => { e[j] += v * pw * (div ? -1 : 1); });
    }
    return { body, a: `M${e[0]}L${e[1]}T${e[2]}` };
  },
  adjoint: (s, r) => {
    const g = pick(r, ['SU', 'SO', 'Sp']), n = int(r, 2, 3 * s + 2);
    return { body: `${g} ${n}`, a: g === 'SU' ? n * n - 1 : g === 'SO' ? (n * (n - 1)) / 2 : n * (2 * n + 1) };
  },
  spin: (s, r) => {
    const ss = Array.from({ length: s + 1 }, () => (r() < 0.5 ? String(int(r, 0, s)) : `${2 * int(r, 0, s) + 1}/2`));
    return { body: ss.join(' '), a: ss.reduce((t, x) => t * (x.includes('/') ? Number(x.split('/')[0]) + 1 : 2 * Number(x) + 1), 1) };
  },
  mc2: (s, r) => { const m = int(r, 1, Math.min(10 ** s, 5000)); return { body: String(m), a: (BigInt(m) * 90000000000000000n).toString() }; },
  det: (s, r) => {
    const n = s <= 2 ? 2 : 3, lim = 3 * s;
    const m = Array.from({ length: n }, () => Array.from({ length: n }, () => int(r, -lim, lim)));
    const d = (x) => (x.length === 2 ? x[0][0] * x[1][1] - x[0][1] * x[1][0] : x[0].reduce((t, v, j) => t + (j % 2 ? -1 : 1) * v * d(x.slice(1).map((row) => row.filter((_, k) => k !== j))), 0));
    return { body: m.map((row) => row.join(' ')).join(';'), a: d(m) };
  },
  cmul: (s, r) => {
    const [a, b, c, d] = [0, 0, 0, 0].map(() => int(r, -(10 ** s), 10 ** s));
    const x = a * c - b * d, y = a * d + b * c;
    return { body: `${a} ${b} ${c} ${d}`, a: `${x}${y < 0 ? '-' : '+'}${Math.abs(y)}i` };
  },
  deriv: (s, r) => {
    const deg = int(r, 1, s + 1), terms = [[deg, nonzero(r, 9)]];
    for (let p = deg - 1; p >= 0; p--) if (r() < 0.6) terms.push([p, nonzero(r, 9)]);
    return { body: formatPoly(terms), a: formatPoly(terms.filter(([p]) => p > 0).map(([p, k]) => [p - 1, p * k])) };
  },
  integ: (s, r) => {
    const deg = int(r, 0, s), terms = [[deg, (deg + 1) * nonzero(r, 5)]];
    for (let p = deg - 1; p >= 0; p--) if (r() < 0.6) terms.push([p, (p + 1) * nonzero(r, 5)]);
    const t = int(r, 1, 2 * s);
    return { body: `${formatPoly(terms)} 0 ${t}`, a: terms.reduce((v, [p, k]) => v + (k / (p + 1)) * t ** (p + 1), 0) };
  },
};

export function makeFrontier(family, size, rand) {
  const make = MAKERS[family];
  if (!make || !FRONTIER.includes(family)) throw new Error('unknown frontier task');
  const s = Math.max(1, Math.min(4, Math.floor(Number(size)) || 1));
  const t = make(s, rand);
  return { q: `${family} ${t.body}=`, a: String(t.a) };
}
