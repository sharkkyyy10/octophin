// scratchpad.js — structured tasks with the work shown: arithmetic reduced one operation per step
// (the leftmost '*' while any remains, then the leftmost '+' or '-'), and table sums as running
// totals. The question and final answer are exactly those of world/structures.js for the same rand.
import { makeStructure } from './structures.js';

export const WORKED = ['calc', 'sum'];

// numbers and operators; a '-' is a sign when it starts the expression or follows an operator
function tokens(s) {
  const t = [];
  for (let i = 0; i < s.length;) {
    const c = s[i];
    if (/\d/.test(c) || (c === '-' && (t.length === 0 || typeof t.at(-1) === 'string'))) {
      let j = i + 1;
      while (j < s.length && /\d/.test(s[j])) j++;
      t.push(Number(s.slice(i, j)));
      i = j;
    } else { t.push(c); i++; }
  }
  return t;
}

function calcSteps(expr) {
  let t = tokens(expr);
  const out = [];
  while (t.length > 1) {
    let i = t.indexOf('*');
    if (i < 0) i = 1;
    const a = t[i - 1], b = t[i + 1], op = t[i];
    const v = op === '*' ? a * b : op === '+' ? a + b : a - b;
    t = [...t.slice(0, i - 1), v, ...t.slice(i + 2)];
    out.push(t.join(''));
  }
  return out;
}

export function withWork(family, size, rand) {
  if (!WORKED.includes(family)) throw new Error('no worked form');
  const p = makeStructure(family, size, rand);
  let steps;
  if (family === 'calc') steps = calcSteps(p.q.slice(5, -1));
  else {
    const [rows, col] = p.q.slice(4, -1).split(' ? ');
    const c = Number(col.slice(3));
    let total = 0;
    steps = rows.split(';').map((r) => String((total += Number(r.split(',')[c]))));
  }
  return { q: p.q, a: steps.join('|'), answer: p.a };
}
