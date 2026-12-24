// genome-evolve.js — structural evolution of genomes for the genome machine (brain/vm.js):
// mutations, crossover, and a MAP-Elites archive (cells: program length x loops x fast memory).
// Every function returns a normalised genome and never changes its input.
import { OPS, MAX_PROG, normalise } from './vm.js';

export const MUTATIONS = [
  (g, rand) => {
    const { prog, blocks } = normalise(g);
    if (prog.length === 0) return normalise(g);
    const idx = Math.floor(rand() * prog.length);
    const ins = [...prog[idx]];
    const field = Math.floor(rand() * 5);
    // draw each field from its own range, so every op and every weight block is equally likely
    const val = field === 0 ? 1 + Math.floor(rand() * 9) : field === 4 ? Math.floor(rand() * Math.max(blocks, 16)) : Math.floor(rand() * 16);
    ins[field] = val;
    const newProg = [...prog.slice(0, idx), ins, ...prog.slice(idx + 1)];
    return normalise({ ...g, prog: newProg });
  },
  (g, rand) => {
    const { prog, blocks } = normalise(g);
    if (prog.length >= MAX_PROG) return normalise(g);
    const idx = Math.floor(rand() * (prog.length + 1));
    const op = 1 + Math.floor(rand() * 6);
    const newIns = [op, Math.floor(rand() * 10), Math.floor(rand() * 10), Math.floor(rand() * 10), Math.floor(rand() * 10)];
    const newProg = [...prog.slice(0, idx), newIns, ...prog.slice(idx)];
    return normalise({ ...g, prog: newProg });
  },
  (g, rand) => {
    const { prog } = normalise(g);
    if (prog.length <= 1) return normalise(g);
    const idx = Math.floor(rand() * prog.length);
    const newProg = [...prog.slice(0, idx), ...prog.slice(idx + 1)];
    return normalise({ ...g, prog: newProg });
  },
  (g, rand) => {
    const { prog, blocks } = normalise(g);
    if (prog.length >= MAX_PROG) return normalise(g);
    const idx = Math.floor(rand() * prog.length);
    const len = 1 + Math.floor(rand() * 3);
    const end = Math.min(idx + len, prog.length);
    if (prog.length + (end - idx) > MAX_PROG) return normalise(g);
    const dup = prog.slice(idx, end).map((x) => [...x]);
    const newProg = [...prog.slice(0, end), ...dup, ...prog.slice(end)]; // the run, then its copy
    return normalise({ ...g, prog: newProg });
  },
  (g, rand) => {
    const { prog, blocks } = normalise(g);
    if (prog.length >= MAX_PROG) return normalise(g);
    const idx = Math.floor(rand() * prog.length);
    const n = 1 + Math.floor(rand() * 3);
    const r = Math.floor(rand() * 4);
    const newIns = [OPS.LOOP, 0, n, r, 0];
    const newProg = [...prog.slice(0, idx), newIns, ...prog.slice(idx)];
    return normalise({ ...g, prog: newProg });
  },
  (g, rand) => {
    const { prog, blocks, D, K, S } = normalise(g);
    if (blocks >= 32) return normalise(g); // at the block cap a new block cannot exist
    const newBlocks = blocks + 1;
    let newProg = prog.map((x) => [...x]);
    let hasMatvec = false;
    for (const ins of newProg) {
      if (ins[0] === OPS.MATVEC) {
        hasMatvec = true;
        break;
      }
    }
    if (!hasMatvec) {
      if (newProg.length >= MAX_PROG) return normalise(g); // no room to insert without losing the last instruction
      const newIns = [OPS.MATVEC, K, K, 0, blocks];
      const idx = Math.floor(rand() * (newProg.length + 1));
      newProg = [...newProg.slice(0, idx), newIns, ...newProg.slice(idx)];
    }
    // point one random MATVEC at the new block (index blocks, the last of newBlocks)
    const mv = newProg.map((x, i) => (x[0] === OPS.MATVEC ? i : -1)).filter((i) => i >= 0);
    newProg[mv[Math.floor(rand() * mv.length)]][4] = blocks;
    return normalise({ ...g, prog: newProg, blocks: newBlocks });
  },
  (g, rand) => {
    const { prog, blocks, D, K, S } = normalise(g);
    if (prog.length + 2 > MAX_PROG) return normalise(g);
    const fwIns = [OPS.FASTWRITE, K, 0, K, 0];
    const frIns = [OPS.FASTREAD, K, K, 0, 0];
    // insert the write, then the read at a later place: exactly two new instructions
    const newProg = prog.map((x) => [...x]);
    const i1 = Math.floor(rand() * (newProg.length + 1));
    newProg.splice(i1, 0, fwIns);
    const i2 = i1 + 1 + Math.floor(rand() * (newProg.length - i1));
    newProg.splice(i2, 0, frIns);
    return normalise({ ...g, prog: newProg });
  }
];

// 1-2 mutations; one that changes nothing (a growth step at a size cap) is retried, and long
// programs are pushed back towards compactness (deletion half the time above 48 instructions),
// against the bloat evolved programs tend to.
const REMOVE = 2;
export function mutate(g, rand) {
  const start = normalise(g);
  const count = 1 + Math.floor(rand() * 2);
  let current = start;
  for (let i = 0; i < count; i++) {
    for (let attempt = 0; attempt < 8; attempt++) {
      const pick = current.prog.length > 48 && rand() < 0.5 ? REMOVE : Math.floor(rand() * MUTATIONS.length);
      const next = MUTATIONS[pick](current, rand);
      if (JSON.stringify(next) !== JSON.stringify(current)) { current = next; break; }
    }
  }
  return normalise(current);
}

export function crossover(a, b, rand) {
  const { D, K, S, blocks: aBlocks, prog: aProg } = normalise(a);
  const { blocks: bBlocks, prog: bProg } = normalise(b);
  const blocks = Math.max(aBlocks, bBlocks);
  const i = Math.floor(rand() * (aProg.length + 1));
  const j = Math.floor(rand() * (bProg.length + 1));
  let prog = [...aProg.slice(0, i), ...bProg.slice(j)];
  if (prog.length === 0) prog = [...aProg];
  prog = prog.slice(0, MAX_PROG);
  return normalise({ D, K, S, blocks, prog });
}

export function cellOf(g) {
  const { prog } = normalise(g);
  const hasLoop = prog.some((x) => x[0] === OPS.LOOP);
  const hasFast = prog.some((x) => x[0] === OPS.FASTREAD) || prog.some((x) => x[0] === OPS.FASTWRITE);
  const len = Math.min(7, Math.floor(prog.length / 4));
  return `${len}:${hasLoop ? 1 : 0}:${hasFast ? 1 : 0}`;
}

export class Archive {
  constructor() {
    this.cells = new Map();
  }

  offer(genome, fitness, extra = {}) {
    if (!Number.isFinite(fitness)) return false; // a NaN would lock the cell forever
    const key = cellOf(genome);
    const entry = this.cells.get(key);
    if (entry === undefined) {
      this.cells.set(key, { genome, fitness, ...extra });
      return true;
    }
    if (fitness < entry.fitness) {
      this.cells.set(key, { genome, fitness, ...extra });
      return true;
    }
    return false;
  }

  elites() {
    return Array.from(this.cells.values());
  }

  best() {
    let best = null;
    let minFit = Infinity;
    for (const entry of this.cells.values()) {
      if (entry.fitness < minFit) {
        minFit = entry.fitness;
        best = entry;
      }
    }
    return best;
  }

  sample(rand) {
    const entries = this.elites();
    if (entries.length === 0) return null;
    return entries[Math.floor(rand() * entries.length)];
  }
}
