// Contributor reputation and re-computation checks (Phase 6).
//   * Each anonymous browser key has a record { a: accepted, n: submitted, banned }.
//     Its weight in the median is (a + 1) / (n + 2): a newcomer counts one half, a perfect
//     record approaches 1, and nobody can ever count for more than one honest contributor.
//     Updates without a key count one half and can never be re-checked.
//   * A secret, unpredictable 5% of checkable updates (at least one when there are any) is
//     re-trained in CI from its recorded seed and step count; a key whose update does not
//     reproduce is banned, and all its updates are dropped.
import crypto from 'node:crypto';
import { rng } from '../brain/brain.js';

export function weight(rep, who) {
  if (!who) return 0.5;
  const r = rep[who];
  if (!r) return 0.5;
  if (r.banned) return 0;
  return (r.a + 1) / (r.n + 2);
}

// Coordinate-wise weighted median of one coordinate's values.
export function weightedMedian(values, weights) {
  const idx = values.map((_, i) => i).filter((i) => weights[i] > 0).sort((x, y) => values[x] - values[y]);
  if (idx.length === 0) return 0;
  const total = idx.reduce((t, i) => t + weights[i], 0);
  let acc = 0;
  for (let k = 0; k < idx.length; k++) {
    acc += weights[idx[k]];
    if (acc * 2 > total + 1e-12) return values[idx[k]];
    if (Math.abs(acc * 2 - total) <= 1e-12) return (values[idx[k]] + values[idx[k + 1] ?? idx[k]]) / 2;
  }
  return values[idx[idx.length - 1]];
}

// Which updates to re-check: chosen by a key only CI knows, so contributors cannot predict it.
export function pickRechecks(n, { key, salt, frac = 0.05, max = 5 }) {
  if (n === 0) return [];
  const seed = crypto.createHmac('sha256', key).update(`recheck:${salt}`).digest().readUInt32BE(0);
  const r = rng(seed);
  const picked = [];
  for (let i = 0; i < n; i++) if (r() < frac) picked.push(i);
  if (picked.length === 0) picked.push(Math.floor(r() * n));
  return picked.slice(0, max);
}

export function record(rep, who, accepted) {
  if (!who) return;
  const r = (rep[who] ||= { a: 0, n: 0 });
  r.n++;
  if (accepted) r.a++;
}

export function ban(rep, who) {
  if (!who) return;
  rep[who] = { ...(rep[who] || { a: 0, n: 0 }), banned: true };
}

// Keeps the record small: banned keys first, then the most active.
export function capReputation(rep, cap = 5000) {
  const keys = Object.keys(rep);
  if (keys.length <= cap) return rep;
  keys.sort((x, y) => (rep[y].banned ? 1e9 : rep[y].n) - (rep[x].banned ? 1e9 : rep[x].n));
  return Object.fromEntries(keys.slice(0, cap).map((k) => [k, rep[k]]));
}
