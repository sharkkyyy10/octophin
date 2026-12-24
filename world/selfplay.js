// selfplay.js — an endless curriculum of tasks with exact answers (addition, reversal, sorting,
// counting) and the Goldilocks controller that keeps each family where the solver succeeds about
// half the time. Deterministic for a given rand.
export const FAMILIES = ['add', 'reverse', 'sort', 'count'];
export const MAX_LEVEL = { add: 12, reverse: 20, sort: 20, count: 30 };

export function makeTask(family, level, rand) {
  if (!FAMILIES.includes(family)) {
    throw new Error('unknown family');
  }

  if (family === 'add') {
    let x = '';
    let y = '';
    // numbers never start with a zero
    for (let i = 0; i < level; i++) x += i === 0 ? 1 + Math.floor(rand() * 9) : Math.floor(rand() * 10);
    for (let i = 0; i < level; i++) y += i === 0 ? 1 + Math.floor(rand() * 9) : Math.floor(rand() * 10);
    return { q: `${x}+${y}=`, a: String(BigInt(x) + BigInt(y)) };
  }

  if (family === 'reverse') {
    let s = '';
    for (let i = 0; i < level; i++) {
      s += String.fromCharCode(97 + Math.floor(rand() * 26));
    }
    return { q: `rev ${s}=`, a: [...s].reverse().join('') };
  }

  if (family === 'sort') {
    let s = '';
    for (let i = 0; i < level; i++) {
      s += String.fromCharCode(48 + Math.floor(rand() * 10));
    }
    return { q: `sort ${s}=`, a: [...s].sort().join('') };
  }

  if (family === 'count') {
    let s = '';
    for (let i = 0; i < level; i++) {
      s += rand() < 0.5 ? 'x' : 'o'; // the seeded rand, so tasks are reproducible
    }
    return { q: `count ${s}=`, a: String([...s].filter((c) => c === 'x').length) };
  }

  throw new Error('unknown family');
}

export function line(task) {
  return task.q + task.a + '\n';
}

export class Goldilocks {
  constructor(families) {
    this.families = families;
    this.levels = new Map();
    this.ema = new Map();
    this.n = new Map();
    for (const f of families) {
      this.levels.set(f, 1);
      this.ema.set(f, 0.5);
      this.n.set(f, 0);
    }
  }

  level(f) {
    return this.levels.get(f);
  }

  record(f, level, solved) {
    const currentLevel = this.level(f);
    if (level !== currentLevel) return; // probes at rehearsal levels do not move the controller
    const ema = this.ema.get(f);
    const n = this.n.get(f);
    const newEma = 0.9 * ema + 0.1 * (solved ? 1 : 0);
    const newN = n + 1;
    this.ema.set(f, newEma);
    this.n.set(f, newN);

    if (newN >= 10) {
      if (newEma > 0.7 && currentLevel < MAX_LEVEL[f]) {
        this.levels.set(f, currentLevel + 1);
        this.ema.set(f, 0.5);
        this.n.set(f, 0);
      } else if (newEma < 0.3 && currentLevel > 1) {
        this.levels.set(f, currentLevel - 1);
        this.ema.set(f, 0.5);
        this.n.set(f, 0);
      }
    }
  }

  pick(rand) {
    const families = this.families;
    const randFamily = Math.floor(rand() * families.length);
    const family = families[randFamily];
    const currentLevel = this.level(family);
    let level;
    if (rand() < 0.2) {
      level = 1 + Math.floor(rand() * currentLevel);
    } else {
      level = currentLevel;
    }
    return { family, level };
  }
}
