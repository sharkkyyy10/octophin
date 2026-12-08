// arc-augment.js — augmentations for learning from one ARC task: the 8 rotations and
// reflections of the plane, and relabellings of the colours. Every augmentation is exactly
// undoable. Pure JavaScript; inputs are never mutated.
const tr = (g) => g[0].map((_, x) => g.map((r) => r[x]));
const fh = (g) => g.map((r) => [...r].reverse());
const fv = (g) => [...g].reverse().map((r) => [...r]);
const id = (g) => g.map((r) => [...r]);

export const D4 = [
  [id, id],
  [(g) => fh(tr(g)), (g) => tr(fh(g))], // rotate 90 clockwise
  [(g) => fh(fv(g)), (g) => fv(fh(g))], // rotate 180
  [(g) => tr(fh(g)), (g) => fh(tr(g))], // rotate 270 clockwise
  [fh, fh], // mirror left-right
  [fv, fv], // mirror top-bottom
  [tr, tr], // transpose
  [(g) => fh(fv(tr(g))), (g) => tr(fv(fh(g)))], // anti-transpose
];

export function permuteColours(g, perm) {
  return g.map((r) => r.map((v) => perm[v]));
}

export function randomPerm(rand, keepZero = false) {
  const p = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const lo = keepZero ? 1 : 0;
  for (let i = 9; i > lo; i--) {
    const j = lo + Math.floor(rand() * (i - lo + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}

export function invertPerm(p) {
  const inv = new Array(p.length);
  p.forEach((v, i) => { inv[v] = i; });
  return inv;
}

export function augmentPair(pair, k, perm) {
  return { input: permuteColours(D4[k][0](pair.input), perm), output: permuteColours(D4[k][0](pair.output), perm) };
}
