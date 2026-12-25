// structures.js — symbolic and structured worlds with exact answers: arithmetic, logic, bracket
// matching, folder trees, JSON paths and tables. Every task is a question ending in '=' and a short
// answer; only the given rand is used, so a seed always gives the same tasks.

export const STRUCTURES = ['calc', 'bool', 'bal', 'tree', 'json', 'sum'];
export const MAX_SIZE = { calc: 6, bool: 6, bal: 8, tree: 8, json: 4, sum: 5 };

const int = (rand, n) => Math.floor(rand() * n);
const pick = (rand, xs) => xs[int(rand, xs.length)];
const FOLDERS = ['a', 'b', 'c', 'd'];

function calc(size, rand) {
  const digits = Array.from({ length: size + 1 }, () => int(rand, 10));
  const ops = Array.from({ length: size }, () => pick(rand, ['+', '-', '*']));
  // * binds first, then + and - left to right
  let total = 0, sign = 1, term = digits[0];
  for (let i = 0; i < size; i++) {
    if (ops[i] === '*') term *= digits[i + 1];
    else { total += sign * term; sign = ops[i] === '+' ? 1 : -1; term = digits[i + 1]; }
  }
  total += sign * term;
  let body = String(digits[0]);
  for (let i = 0; i < size; i++) body += ops[i] + digits[i + 1];
  return { q: `calc ${body}=`, a: String(total) };
}

function bool(size, rand) {
  const lits = Array.from({ length: size + 1 }, () => ({ neg: rand() < 0.3, val: rand() < 0.5 }));
  const ops = Array.from({ length: size }, () => pick(rand, ['&', '|']));
  // ! first, then &, then |: the formula is true when any &-group is all true
  let any = false, group = lits[0].neg ? !lits[0].val : lits[0].val;
  for (let i = 0; i < size; i++) {
    const v = lits[i + 1].neg ? !lits[i + 1].val : lits[i + 1].val;
    if (ops[i] === '&') group = group && v;
    else { any = any || group; group = v; }
  }
  any = any || group;
  let body = '';
  for (let i = 0; i <= size; i++) body += (i ? ops[i - 1] : '') + (lits[i].neg ? '!' : '') + (lits[i].val ? 'T' : 'F');
  return { q: `bool ${body}=`, a: any ? 'T' : 'F' };
}

const PAIRS = [['(', ')'], ['[', ']'], ['{', '}']];
function isBalanced(s) {
  const close = { ')': '(', ']': '[', '}': '{' }, st = [];
  for (const c of s) { if ('([{'.includes(c)) st.push(c); else if (st.pop() !== close[c]) return false; }
  return st.length === 0;
}
function bal(size, rand) {
  let s = '';
  if (rand() < 0.5) {
    // a balanced string: open while pairs remain, close when the stack must be emptied
    const st = [];
    let open = size;
    while (s.length < 2 * size) {
      if (open > 0 && (st.length === 0 || rand() < 0.5)) { const p = pick(rand, PAIRS); st.push(p[1]); s += p[0]; open--; }
      else s += st.pop();
    }
  } else {
    for (let i = 0; i < 2 * size; i++) s += pick(rand, ['(', ')', '[', ']', '{', '}']);
  }
  return { q: `bal ${s}=`, a: isBalanced(s) ? 'yes' : 'no' };
}

function tree(size, rand) {
  const paths = new Set();
  while (paths.size < size + 1) {
    const depth = int(rand, 4); // 0-3 folders
    const dirs = Array.from({ length: depth }, () => pick(rand, FOLDERS));
    const name = Array.from({ length: 1 + int(rand, 3) }, () => String.fromCharCode(97 + int(rand, 26))).join('');
    paths.add([...dirs, `${name}.txt`].join('/'));
  }
  const list = [...paths], f = pick(rand, FOLDERS);
  return { q: `tree ${list.join(' ')} ? ${f}=`, a: String(list.filter((p) => p.startsWith(`${f}/`)).length) };
}

function json(size, rand) {
  // one path of exactly `size` levels, with up to one extra integer leaf per level
  const keys = [];
  const build = (level) => {
    const obj = {}, k = pick(rand, FOLDERS);
    keys.push(k);
    if (level === size) obj[k] = int(rand, 100);
    else obj[k] = build(level + 1);
    if (rand() < 0.5) { const other = FOLDERS.filter((x) => x !== k); obj[pick(rand, other)] = int(rand, 100); }
    return obj;
  };
  const root = build(1);
  let v = root;
  for (const k of keys) v = v[k];
  return { q: `json ${JSON.stringify(root)} ? ${keys.join('.')}=`, a: String(v) };
}

function sum(size, rand) {
  const rows = Array.from({ length: size + 1 }, () => Array.from({ length: 3 }, () => int(rand, 10)));
  const c = int(rand, 3);
  return { q: `sum ${rows.map((r) => r.join(',')).join(';')} ? col${c}=`, a: String(rows.reduce((t, r) => t + r[c], 0)) };
}

const MAKERS = { calc, bool, bal, tree, json, sum };

export function makeStructure(family, size, rand) {
  const make = MAKERS[family];
  if (!make || !STRUCTURES.includes(family)) throw new Error('unknown structure');
  return make(Math.max(1, size | 0), rand);
}
