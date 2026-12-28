// programs.js — answer a science task by writing a short program instead of the number. A strict
// calculator (no eval, its own parser) runs the program; the creature only has to choose the
// method and copy the right numbers, and the calculator does the digits exactly.
//
// Language: whole numbers, + - * / % ^, unary minus, parentheses, g(a,b) for the greatest common
// divisor and p(n) for "is n prime" (1 or 0). Division must be exact; every value must stay a safe
// integer; numbers have no leading zeros; anything else makes the program invalid (null).
//
// Variable binding: $1 .. $99 stand for the question's own numbers (the first, second, ... one), so
// a program can state the law (force: $1*$2) without copying digits. The calculator binds them.
// A reference takes every digit after the $, so $12 is the twelfth number.
import { MASS } from './science.js';

export const PROGRAM_MAX = 200;   // characters
const POW_MAX = 64;               // largest exponent
const PRIME_MAX = 1e10;           // largest number p() will test (at most 1e5 trial divisions)

const safe = (x) => (Number.isSafeInteger(x) ? x + 0 : null); // + 0 turns -0 into 0
const gcd = (a, b) => (b === 0 ? a : gcd(b, a % b));
function isPrime(n) {
  if (n < 2) return false;
  if (n % 2 === 0) return n === 2;
  for (let d = 3; d * d <= n; d += 2) if (n % d === 0) return false;
  return true;
}

// Runs a program; returns its integer value, or null when the program is not valid.
export function runProgram(src, bound = []) {
  if (typeof src !== 'string' || src.length === 0 || src.length > PROGRAM_MAX || !/^[0-9+\-*/%^(),gp$]+$/.test(src)) return null;
  let i = 0;
  const fail = () => { throw new Error('invalid'); };
  const need = (x) => (x === null ? fail() : x);
  const eat = (c) => { if (src[i] === c) { i++; return true; } return false; };
  function expr() {
    let v = term();
    for (;;) {
      if (eat('+')) v = need(safe(v + term()));
      else if (eat('-')) v = need(safe(v - term()));
      else return v;
    }
  }
  function term() {
    let v = unary();
    for (;;) {
      if (eat('*')) v = need(safe(v * unary()));
      else if (eat('/')) { const d = unary(); if (d === 0 || v % d !== 0) fail(); v = need(safe(v / d)); }
      else if (eat('%')) { const d = unary(); if (d <= 0 || v < 0) fail(); v = need(safe(v % d)); }
      else return v;
    }
  }
  function unary() { return eat('-') ? need(safe(-unary())) : power(); }
  function power() {
    const b = atom();
    if (!eat('^')) return b;
    const e = unary();
    if (e < 0 || e > POW_MAX) fail();
    let v = 1;
    for (let k = 0; k < e; k++) v = need(safe(v * b));
    return v;
  }
  function atom() {
    if (eat('(')) { const v = expr(); if (!eat(')')) fail(); return v; }
    if (src[i] === 'g' || src[i] === 'p') {
      const f = src[i++];
      if (!eat('(')) fail();
      const a = expr();
      if (f === 'g') {
        if (!eat(',')) fail();
        const b = expr();
        if (!eat(')') || a < 0 || b < 0 || (a === 0 && b === 0)) fail();
        return gcd(a, b);
      }
      if (!eat(')') || a < 0 || a > PRIME_MAX) fail();
      return isPrime(a) ? 1 : 0;
    }
    if (eat('$')) {
      const s = i;
      while (src[i] >= '0' && src[i] <= '9') i++;
      if (i === s || i - s > 2 || src[s] === '0') fail();
      return need(safe(Array.isArray(bound) ? bound[Number(src.slice(s, i)) - 1] : undefined));
    }
    const s = i;
    while (src[i] >= '0' && src[i] <= '9') i++;
    if (i === s || i - s > 16 || (src[s] === '0' && i - s > 1)) fail();
    return need(safe(Number(src.slice(s, i))));
  }
  try {
    const v = expr();
    return i === src.length ? safe(v) : null;
  } catch { return null; }
}

// The answer a program gives to a task of this family, as the task would write it, or null.
export function programAnswer(family, src, bound = []) {
  const v = runProgram(src, bound);
  if (v === null) return null;
  if (family === 'prime') return v === 1 ? 'yes' : v === 0 ? 'no' : null;
  return String(v);
}

const neg = (n) => (n < 0 ? `(${n})` : String(n));
const times = (...fs) => fs.filter((f, k) => k === 0 || f !== 1).join('*');

// atom occurrences of a formula with at most one level of brackets (all the science world makes):
// [{ el, n, k }] where n is the count and k the bracket multiplier
function occurrences(formula) {
  const out = [];
  const re = /\(([^()]*)\)(\d*)|([A-Z][a-z]?)(\d*)/g;
  let m;
  while ((m = re.exec(formula))) {
    if (m[1] !== undefined) {
      const k = m[2] ? Number(m[2]) : 1;
      const inner = /([A-Z][a-z]?)(\d*)/g;
      let a;
      while ((a = inner.exec(m[1]))) out.push({ el: a[1], n: a[2] ? Number(a[2]) : 1, k });
    } else out.push({ el: m[3], n: m[4] ? Number(m[4]) : 1, k: 1 });
  }
  return out;
}

// The question's numbers in order (non-numbers such as formulas become NaN and cannot be bound).
export function questionNumbers(q) {
  const sp = q.indexOf(' ');
  return q.slice(sp + 1, -1).split(' ').map((x) => (/^-?\d+$/.test(x) ? Number(x) : NaN));
}

// Every number written anywhere in the question's arguments, in order, including the counts
// inside a chemical formula ('mass H2(CO2)3=' gives [2, 2, 3]). For questions whose arguments are
// all plain numbers this is the same list as questionNumbers.
export function questionRuns(q) {
  const sp = q.indexOf(' ');
  return (q.slice(sp + 1, -1).match(/-?\d+/g) || []).map(Number);
}

// Like boundProgramFor, but chemistry also points at the formula's counts instead of copying
// them: the creature writes the atomic masses and the structure, the calculator binds the counts.
export function bindAllProgramFor(q) {
  const sp = q.indexOf(' ');
  const family = q.slice(0, sp), args = q.slice(sp + 1, -1).split(' ');
  if (family !== 'atoms' && family !== 'mass') return boundProgramFor(q);
  const formula = args[args.length - 1];
  let ref = 1;
  const terms = [];
  const re = /\(([^()]*)\)(\d*)|([A-Z][a-z]?)(\d*)/g;
  let m;
  const term = (el, n, k) => {
    if (family === 'atoms' && el !== args[0]) return;
    const parts = family === 'mass' ? [String(MASS[el])] : [];
    if (n) parts.push(n); if (k) parts.push(k);
    terms.push(parts.length ? parts.join('*') : '1');
  };
  while ((m = re.exec(formula))) {
    if (m[1] !== undefined) {
      const inner = [], ire = /([A-Z][a-z]?)(\d*)/g;
      let x;
      while ((x = ire.exec(m[1]))) inner.push({ el: x[1], n: x[2] ? `$${ref++}` : '' });
      const k = m[2] ? `$${ref++}` : '';
      for (const o of inner) term(o.el, o.n, k);
    } else term(m[3], m[4] ? `$${ref++}` : '', '');
  }
  if (family === 'mass' && (!terms.length || terms.some((t) => t.startsWith('undefined')))) throw new Error('unknown formula');
  return terms.length ? terms.join('+') : '0';
}

// The law with variables instead of numbers; formula families keep their numeric program.
const LAWS = { gcd: 'g($1,$2)', mod: '$1%$2', prime: 'p($1)', pow: '$1^$2', solve: '($3-$2)/$1', velocity: '$1+$2*$3',
  distance: '$1*$3+$2*$3*$3/2', current: '$1/$2', force: '$1*$2', energy: '$1*$2*$2/2' };
export function boundProgramFor(q) {
  const family = q.slice(0, q.indexOf(' '));
  return LAWS[family] || programFor(q);
}

// The canonical program for a science question ('family args='), used as the training target.
export function programFor(q) {
  const sp = q.indexOf(' ');
  if (sp < 1 || !q.endsWith('=')) throw new Error('not a science question');
  const family = q.slice(0, sp);
  const args = q.slice(sp + 1, -1).split(' ');
  const n = args.map(Number);
  switch (family) {
    case 'gcd': return `g(${n[0]},${n[1]})`;
    case 'mod': return `${n[0]}%${n[1]}`;
    case 'prime': return `p(${n[0]})`;
    case 'pow': return `${n[0]}^${n[1]}`;
    case 'solve': return `(${neg(n[2])}-${neg(n[1])})/${neg(n[0])}`;   // k x + b = c  ->  x = (c - b) / k
    case 'velocity': return `${n[0]}+${n[1]}*${n[2]}`;                 // v = u + a t
    case 'distance': return `${n[0]}*${n[2]}+${n[1]}*${n[2]}*${n[2]}/2`; // s = u t + a t^2 / 2
    case 'current': return `${n[0]}/${n[1]}`;                          // I = V / R
    case 'force': return `${n[0]}*${n[1]}`;                            // F = m a
    case 'energy': return `${n[0]}*${n[1]}*${n[1]}/2`;                 // E = m v^2 / 2
    case 'atoms': {
      const terms = occurrences(args[1]).filter((o) => o.el === args[0]).map((o) => times(o.n, o.k));
      return terms.length ? terms.join('+') : '0';
    }
    case 'mass': {
      const occ = occurrences(args[0]);
      if (!occ.length || occ.some((o) => !(o.el in MASS))) throw new Error('unknown formula');
      return occ.map((o) => times(MASS[o.el], o.n, o.k)).join('+');
    }
    default: throw new Error('unknown science task');
  }
}
