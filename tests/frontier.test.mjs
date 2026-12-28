// Frontier: particle physics, field theory and higher maths with exact answers, each checked here by
// an independent evaluator: quark charges, conservation laws in decays, dimensional analysis,
// gauge-group dimensions, spin states, E = mc^2, determinants, complex products, derivatives and
// definite integrals of polynomials.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rng } from '../brain/brain.js';
import { FRONTIER, FRONTIER_MAX, makeFrontier, PARTICLES } from '../world/frontier.js';

// ---- independent checkers
const QUARK3 = { u: 2, c: 2, t: 2, d: -1, s: -1, b: -1 }; // charge times 3
function hadronCharge(h) {
  let q3 = 0;
  for (const ch of h) { const lower = ch.toLowerCase(); assert.ok(lower in QUARK3, ch); q3 += ch === lower ? QUARK3[lower] : -QUARK3[lower]; }
  return q3;
}
function hadronOk(h) {
  if (h.length === 2) return (h[0] === h[0].toLowerCase()) !== (h[1] === h[1].toLowerCase()); // quark + antiquark
  if (h.length === 3) return [...h].every((c) => c === c.toLowerCase()) || [...h].every((c) => c === c.toUpperCase());
  return false;
}
const P = { // charge, baryon number, lepton number
  p: [1, 1, 0], n: [0, 1, 0], 'p~': [-1, -1, 0], L: [0, 1, 0], 'e-': [-1, 0, 1], 'e+': [1, 0, -1], v: [0, 0, 1], 'v~': [0, 0, -1],
  'mu-': [-1, 0, 1], 'mu+': [1, 0, -1], g: [0, 0, 0], 'pi+': [1, 0, 0], 'pi-': [-1, 0, 0], pi0: [0, 0, 0],
};
const UNITS = { kg: [1, 0, 0], m: [0, 1, 0], s: [0, 0, 1], N: [1, 1, -2], J: [1, 2, -2], W: [1, 2, -3], Pa: [1, -1, -2], Hz: [0, 0, -1] };
function det(m) {
  if (m.length === 2) return m[0][0] * m[1][1] - m[0][1] * m[1][0];
  return m[0].reduce((s, x, j) => s + (j % 2 ? -1 : 1) * x * det(m.slice(1).map((r) => r.filter((_, k) => k !== j))), 0);
}
// polynomial text -> coefficient map {power: coefficient}; accepts the canonical form only
function parsePoly(t) {
  assert.match(t, /^-?(\d*x(\^\d+)?|\d+)([+-](\d*x(\^\d+)?|\d+))*$/, `polynomial ${t}`);
  const out = {}, order = [];
  for (const m of t.matchAll(/([+-]?)(\d*)(x(?:\^(\d+))?)?/g)) {
    if (m[0] === '') continue;
    const sign = m[1] === '-' ? -1 : 1;
    const pow = m[3] ? (m[4] ? Number(m[4]) : 1) : 0;
    const coef = m[2] === '' ? 1 : Number(m[2]);
    assert.ok(!(pow === 0 && m[2] === ''), `bare sign in ${t}`);
    assert.ok(!(pow > 0 && m[2] === '1'), `coefficient 1 written in ${t}`);
    assert.ok(!(pow > 0 && m[2] === '0') && !(coef === 0 && t !== '0'), `zero term in ${t}`);
    assert.ok(!(pow in out), `repeated power in ${t}`);
    out[pow] = sign * coef;
    order.push(pow); // object keys come back in ascending order, so keep the written order here
  }
  assert.deepEqual(order, [...order].sort((x, y) => y - x), `${t} is not in descending powers`);
  return out;
}
const evalPoly = (c, x) => Object.entries(c).reduce((s, [p, k]) => s + k * x ** Number(p), 0);

test('the frontier families and particle table are listed', () => {
  assert.deepEqual(FRONTIER, ['charge', 'decay', 'dim', 'adjoint', 'spin', 'mc2', 'det', 'cmul', 'deriv', 'integ']);
  for (const f of FRONTIER) assert.equal(FRONTIER_MAX[f], 4, f);
  assert.deepEqual(PARTICLES, P);
  assert.throws(() => makeFrontier('alchemy', 1, rng(1)), /unknown frontier task/);
});

test('every frontier task has an exactly correct answer at every size', () => {
  const r = rng(29);
  for (const f of FRONTIER) for (let size = 1; size <= 4; size++) for (let k = 0; k < 40; k++) {
    const { q, a } = makeFrontier(f, size, r);
    assert.match(q, /^[\x20-\x7E]+$/);
    assert.ok(q.startsWith(`${f} `) && q.endsWith('=') && !q.slice(0, -1).includes('='), `${f}: ${q}`);
    assert.equal(typeof a, 'string');
    const body = q.slice(f.length + 1, -1);
    if (f === 'charge') { // hadrons joined by '+', total electric charge (a whole number)
      const hs = body.split('+');
      assert.equal(hs.length, size);
      for (const h of hs) assert.ok(hadronOk(h), h);
      const q3 = hs.reduce((s, h) => s + hadronCharge(h), 0);
      assert.ok(q3 % 3 === 0, `charge ${q3}/3 is a whole number`);
      assert.equal(a, String(q3 / 3));
    }
    if (f === 'decay') { // 'X>Y Z ...': allowed only if charge, baryon and lepton number are all conserved
      const [lhs, rhs] = body.split('>');
      const parts = rhs.split(' ');
      assert.ok(lhs in P && parts.length >= 2 && parts.length <= size + 1 && parts.every((x) => x in P), body);
      const sum = (xs) => xs.reduce((s, x) => s.map((v, i) => v + P[x][i]), [0, 0, 0]);
      assert.equal(a, JSON.stringify(sum([lhs])) === JSON.stringify(sum(parts)) ? 'yes' : 'no');
    }
    if (f === 'dim') { // units joined by * and /, each with an optional ^power; answer 'M<a>L<b>T<c>'
      const toks = body.match(/[*/]?[A-Za-z]+(\^\d+)?/g);
      assert.equal(toks.join(''), body);
      const e = [0, 0, 0];
      toks.forEach((tk, i) => {
        const m = tk.match(/^([*/]?)([A-Za-z]+)(?:\^(\d+))?$/);
        assert.ok(m[2] in UNITS && (i === 0) === (m[1] === ''), tk);
        const k = (m[3] ? Number(m[3]) : 1) * (m[1] === '/' ? -1 : 1);
        UNITS[m[2]].forEach((v, j) => { e[j] += v * k; });
      });
      assert.equal(a, `M${e[0]}L${e[1]}T${e[2]}`);
    }
    if (f === 'adjoint') { // number of force carriers: SU(n) n^2-1, SO(n) n(n-1)/2, Sp(2n) n(2n+1)
      const [g, ns] = body.split(' '), n = Number(ns);
      assert.ok(Number.isInteger(n) && n >= 2);
      assert.equal(a, String(g === 'SU' ? n * n - 1 : g === 'SO' ? (n * (n - 1)) / 2 : g === 'Sp' ? n * (2 * n + 1) : NaN));
    }
    if (f === 'spin') { // spins written as whole numbers or k/2; states of the combined system
      const ss = body.split(' ');
      assert.equal(ss.length, size + 1);
      const states = ss.reduce((s, x) => { const v = x.includes('/') ? Number(x.split('/')[0]) / 2 : Number(x); assert.ok(v * 2 === Math.round(v * 2) && v >= 0); if (x.includes('/')) assert.equal(x.split('/')[0] % 2, 1); return s * (2 * v + 1); }, 1);
      assert.equal(a, String(states));
    }
    if (f === 'mc2') { const m = Number(body); assert.ok(Number.isInteger(m) && m > 0 && m <= 5000); assert.equal(a, (BigInt(m) * 90000000000000000n).toString()); } // c = 3e8 m/s, exact digits
    if (f === 'det') { // rows separated by ';', entries by spaces
      const m = body.split(';').map((row) => row.split(' ').map(Number));
      assert.ok(m.length === (size <= 2 ? 2 : 3) && m.every((row) => row.length === m.length && row.every(Number.isInteger)));
      assert.equal(a, String(det(m)));
    }
    if (f === 'cmul') { // (a+bi)(c+di), written x+yi or x-yi
      const [p, qq, rr, s] = body.split(' ').map(Number);
      const x = p * rr - qq * s, y = p * s + qq * rr;
      assert.equal(a, `${x}${y < 0 ? '-' : '+'}${Math.abs(y)}i`);
    }
    if (f === 'deriv') { // canonical polynomial in, canonical derivative out
      const c = parsePoly(body), d = parsePoly(a);
      assert.ok(Object.keys(c).length >= 1);
      for (const x of [-2, -1, 0, 1, 2, 3]) { // the derivative of sum k x^p is sum k p x^(p-1)
        const want = Object.entries(c).reduce((sum, [pw, k]) => sum + (Number(pw) ? k * Number(pw) * x ** (Number(pw) - 1) : 0), 0);
        assert.equal(evalPoly(d, x), want, `${body} -> ${a}`);
      }
    }
    if (f === 'integ') { // 'P 0 t': exact integral of P from 0 to t
      const [pt, lo, hi] = body.split(' ');
      assert.equal(lo, '0');
      const c = parsePoly(pt), t = Number(hi);
      let v = 0;
      for (const [pw, k] of Object.entries(c)) { const num = k * t ** (Number(pw) + 1); assert.ok(num % (Number(pw) + 1) === 0, 'exact'); v += num / (Number(pw) + 1); }
      assert.equal(a, String(v));
    }
  }
});

test('both answers occur in decays, answers vary, sizes grow, and generation is deterministic', () => {
  const r = rng(5), decay = { yes: 0, no: 0 };
  for (let k = 0; k < 300; k++) decay[makeFrontier('decay', 2, r).a]++;
  assert.ok(decay.yes > 60 && decay.no > 60, JSON.stringify(decay));
  for (const f of FRONTIER) {
    const counts = {}, r1 = rng(7), r2 = rng(7);
    let small = 0, big = 0;
    for (let k = 0; k < 200; k++) { const t = makeFrontier(f, 2, r); counts[t.a] = (counts[t.a] || 0) + 1; small += makeFrontier(f, 1, r1).q.length; big += makeFrontier(f, 4, r2).q.length; }
    if (f !== 'decay') assert.ok(Math.max(...Object.values(counts)) < 100, `${f} answers vary`);
    assert.ok(big > small, `${f} grows with size`);
    assert.deepEqual(makeFrontier(f, 3, rng(9)), makeFrontier(f, 3, rng(9)));
  }
  assert.deepEqual(makeFrontier('det', 9, rng(4)), makeFrontier('det', 4, rng(4)));
  assert.deepEqual(makeFrontier('det', 0, rng(4)), makeFrontier('det', 1, rng(4)));
});

test('the frontier never uses Math.random and questions fit a 128-character window', () => {
  const real = Math.random;
  Math.random = () => { throw new Error('Math.random used'); };
  try {
    const r = rng(11);
    for (const f of FRONTIER) for (let size = 1; size <= 4; size++) for (let k = 0; k < 50; k++) { const t = makeFrontier(f, size, r); assert.ok(t.q.length + t.a.length < 128, t.q); }
  } finally { Math.random = real; }
});
