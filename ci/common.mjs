// Shared helpers for the CI side of the creature.
//
// Exams are the creature's only measure of progress, so they must be impossible to game:
//   * Each examined lesson is cut into 2,000-character blocks. A secret key (EXAM_SEED,
//     a repository secret) decides which blocks are held out. Nobody outside CI knows
//     which parts of the public text the exam comes from.
//   * Training (CI, sleep, visitors' browsers) only ever sees the remaining blocks, and a
//     position's 16-character context never crosses into a held-out block.
//   * Held-out blocks are split into two exams: A (used for decisions) and B (used to
//     confirm them and for the public report). A change must improve A without hurting B.
//   * A warm-up lesson (the short seed text) is examined on itself while it is current, and
//     then drops out of the score, so a tiny text can never outweigh a book.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import * as B from '../brain/brain.js';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const WORK = process.env.OCTOPHIN_WORK ? path.resolve(process.env.OCTOPHIN_WORK) : path.join(ROOT, 'work');
export const CREATURE_FILE = path.join(WORK, 'creature.bin');
export const LINEAGE_FILE = path.join(WORK, 'lineage.json');
export const SETTINGS = JSON.parse(fs.readFileSync(path.join(ROOT, 'creature.config.json'), 'utf8'));

export const BLOCK = 2000;
export const N_CTX = B.DEFAULT_CFG.n;
const DEV_SEED = 'octophin-local-development-only';

export function args() {
  const out = {};
  const a = process.argv.slice(2);
  for (let i = 0; i < a.length; i++) {
    if (a[i].startsWith('--')) {
      const k = a[i].slice(2), v = a[i + 1] && !a[i + 1].startsWith('--') ? a[++i] : 'true';
      out[k] = v;
    }
  }
  return out;
}

export function log(...a) { console.log(`[${new Date().toISOString().slice(11, 19)}]`, ...a); }

export function examSeed() {
  const s = process.env.EXAM_SEED || '';
  if (s.length >= 32) return s;
  if (process.env.CI === 'true') throw new Error('EXAM_SEED secret is missing or shorter than 32 characters');
  if (!examSeed.warned) { log('warning: EXAM_SEED not set; using the local development key (never use it in CI)'); examSeed.warned = true; }
  return DEV_SEED;
}

function hmacUnit(key, msg) {
  return crypto.createHmac('sha256', key).update(msg).digest().readUInt32BE(0) / 4294967296;
}

function hmacInt(key, msg) {
  return crypto.createHmac('sha256', key).update(msg).digest().readUInt32BE(4);
}

// Thresholdout-style noise for gate decisions: Laplace noise of scale SETTINGS.gateNoise, drawn
// from a keyed hash of `salt`, so each accept/reject reveals less about the exams and repeated
// probing stops paying off. Deterministic for CI (same key and salt, same noise); reported scores
// stay exact.
export function gateNoise(salt, scale = SETTINGS.gateNoise ?? 0) {
  if (!scale) return 0;
  const u = hmacUnit(examSeed(), `noise:${salt}`) - 0.5;
  return -scale * Math.sign(u) * Math.log(1 - 2 * Math.min(Math.abs(u), 0.4999999));
}

// Split one lesson into training ranges and the two exams' position lists.
export function splitStage(name, tokens, { warmup = false, key = examSeed(), holdout = SETTINGS.holdoutFrac, count = SETTINGS.evalPositions, sealed = SETTINGS.examCFrac ?? 0.05 } = {}) {
  const n = N_CTX;
  if (warmup) {
    const all = [];
    for (let p = n; p < tokens.length; p++) all.push(p);
    const pick = (salt) => { const r = B.rng(hmacInt(key, `${name}:${salt}`)); return Array.from({ length: count }, () => all[Math.floor(r() * all.length)]); };
    return { train: [[0, tokens.length]], examA: pick('A'), examB: pick('B'), examC: [], heldA: [], heldB: [], heldC: [], heldChars: 0 };
  }
  // Rank the blocks by a keyed hash and hold out exactly `holdout` of them, so the exam
  // size never depends on luck; alternate the held-out blocks between exams A and B.
  const blocks = [];
  for (let s = 0, i = 0; s < tokens.length; s += BLOCK, i++) blocks.push({ i, s, e: Math.min(tokens.length, s + BLOCK) });
  const eligible = blocks.filter((b) => b.e - b.s > n).map((b) => ({ ...b, h: hmacUnit(key, `${name}:${b.i}`) }));
  const k = Math.max(2, Math.round(holdout * eligible.length));
  const heldSet = new Map(eligible.sort((x, y) => x.h - y.h).slice(0, k).map((b, r) => [b.i, r % 2 === 0 ? 'A' : 'B']));
  const train = [], heldA = [], heldB = [];
  for (const b of blocks) {
    const tag = heldSet.get(b.i);
    if (tag === 'A') heldA.push([b.s, b.e]);
    else if (tag === 'B') heldB.push([b.s, b.e]);
    else train.push([b.s, b.e]);
  }
  // Exam C is sealed: a separate keyed choice of about `sealed` of the TRAINING blocks (so exams
  // A and B never change), removed from training and read by no decision, only by the scheduled
  // audit (experiments/audit-examc.mjs). If exam B improves while exam C does not, the gate is
  // being overfitted by selection itself.
  const heldC = [];
  if (sealed > 0) {
    const pool = train.filter(([s, e]) => e - s > n).map(([s, e]) => ({ s, e, h: hmacUnit(key, `${name}:C:${s}`) }));
    const kc = Math.max(1, Math.round(sealed * pool.length));
    const chosen = new Set(pool.sort((x, y) => x.h - y.h).slice(0, Math.min(kc, Math.max(0, pool.length - 1))).map((b) => b.s));
    for (let i = train.length - 1; i >= 0; i--) if (chosen.has(train[i][0])) heldC.unshift(train.splice(i, 1)[0]);
  }
  const heldChars = [...heldA, ...heldB].reduce((t, [s, e]) => t + e - s, 0);
  if (heldA.length === 0 || heldB.length === 0) throw new Error(`lesson "${name}" is too short to hold out two exams; mark it warmup or use a longer text`);
  const sample = (ranges, salt) => {
    const r = B.rng(hmacInt(key, `${name}:exam:${salt}`)), total = ranges.reduce((t, [s, e]) => t + (e - s - n), 0);
    return Array.from({ length: count }, () => {
      let k = Math.floor(r() * total);
      for (const [s, e] of ranges) { const len = e - s - n; if (k < len) return s + n + k; k -= len; }
      return ranges[0][0] + n;
    });
  };
  return { train, examA: sample(heldA, 'A'), examB: sample(heldB, 'B'), examC: heldC.length ? sample(heldC, 'C') : [], heldA, heldB, heldC, heldChars };
}

// Curriculum stages: data/manifest.json lists text files in learning order.
export function loadStages() {
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'manifest.json'), 'utf8'));
  return manifest.stages.map((s) => {
    const tokens = B.encode(fs.readFileSync(path.join(ROOT, 'data', s.file), 'utf8'));
    const split = splitStage(s.name, tokens, { warmup: !!s.warmup });
    if (!s.warmup && split.heldChars < SETTINGS.minHeldChars) {
      throw new Error(`lesson "${s.name}" holds out only ${split.heldChars} characters (minimum ${SETTINGS.minHeldChars})`);
    }
    return { name: s.name, warmup: !!s.warmup, tokens, ...split };
  });
}

// Which stages count towards the score while the creature is on stage `upTo`.
export function scoredStages(stages, upTo) {
  const out = [];
  for (let s = 0; s <= upTo; s++) if (!stages[s].warmup || s === upTo) out.push(s);
  return out;
}

// Fitness = mean bits per character over the scored stages, on exam A or B.
// perStage lists every stage seen so far (warm-up included, for the dashboard).
export function fitness(brain, stages, upTo, exam = 'A') {
  const perStage = [];
  for (let s = 0; s <= upTo; s++) {
    const st = stages[s];
    perStage.push(+(B.evaluate(brain, st.tokens, exam === 'A' ? st.examA : st.examB) / Math.LN2).toFixed(4));
  }
  const scored = scoredStages(stages, upTo);
  const mean = scored.reduce((t, s) => t + perStage[s], 0) / scored.length;
  return { exam, perStage, mean: +mean.toFixed(4) };
}

export function bothExams(brain, stages, upTo) {
  return { A: fitness(brain, stages, upTo, 'A'), B: fitness(brain, stages, upTo, 'B') };
}

function trainPosition(st, rand) {
  const lens = st.train.map(([s, e]) => Math.max(0, e - s - N_CTX)), total = lens.reduce((a, b) => a + b, 0);
  let k = Math.floor(rand() * total);
  for (let i = 0; i < st.train.length; i++) { if (k < lens[i]) return st.train[i][0] + N_CTX + k; k -= lens[i]; }
  return st.train[0][0] + N_CTX;
}

// Batch sampler: mostly the current stage, plus "hippocampal replay" of earlier stages.
export function makeSampler(stages, current, replayFrac, rand) {
  return (size) => {
    const toks = [], poss = [];
    for (let i = 0; i < size; i++) {
      const s = current > 0 && rand() < replayFrac ? Math.floor(rand() * current) : current;
      toks.push(stages[s].tokens);
      poss.push(trainPosition(stages[s], rand));
    }
    return [toks, poss];
  };
}

export function uniformSampler(stages, upTo, rand) {
  return (size) => {
    const toks = [], poss = [];
    for (let i = 0; i < size; i++) {
      const st = stages[Math.floor(rand() * (upTo + 1))];
      toks.push(st.tokens);
      poss.push(trainPosition(st, rand));
    }
    return [toks, poss];
  };
}

// The text visitors' browsers learn from: training blocks only, never an exam block.
export function lessonText(st, maxChars, rand) {
  const parts = st.train.map(([s, e]) => B.decode(st.tokens.subarray(s, e)));
  const text = parts.join('\n\n');
  if (text.length <= maxChars) return text;
  const start = Math.floor(rand() * (text.length - maxChars));
  return text.slice(start, start + maxChars);
}

export function newCreature() {
  const cfg = { ...B.DEFAULT_CFG, A: SETTINGS.initialArms };
  return {
    meta: { name: SETTINGS.name, gen: 0, stage: 0, awake: 'L', born: new Date().toISOString(), sleeps: 0 },
    hemis: { L: B.createBrain(cfg, 1), R: B.createBrain(cfg, 2) },
  };
}

export function loadCreature(file = CREATURE_FILE) {
  if (!fs.existsSync(file)) return null;
  return B.deserializeCreature(fs.readFileSync(file));
}

export function saveCreature(c, file = CREATURE_FILE) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, B.serializeCreature(c));
}

export function loadLineage() {
  return fs.existsSync(LINEAGE_FILE) ? JSON.parse(fs.readFileSync(LINEAGE_FILE, 'utf8')) : { events: [] };
}

export function saveLineage(l) {
  fs.mkdirSync(WORK, { recursive: true });
  fs.writeFileSync(LINEAGE_FILE, JSON.stringify(l, null, 1));
}

export function asleepName(meta) { return meta.awake === 'L' ? 'R' : 'L'; }

export function sample(brain, seed = 7) {
  return B.generate(brain, SETTINGS.samplePrompt, 240, 0.7, B.rng(seed));
}
