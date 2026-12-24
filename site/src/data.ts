// Parsing for everything the site reads from /live/* and /data/*. Release files are
// public and could be anything, so every field is checked before it is used.

export type Hemisphere = "L" | "R";

export interface Status {
  name: string;
  gen: number;
  sleeps: number;
  awake: Hemisphere;
  stage: number;
  stageName: string;
  stages: { name: string; warmup: boolean }[];
  arms: number;
  params: number;
  examA: number | null;
  examB: number | null;
  feedOpen: boolean;
  paused: boolean;
  pauseReason: string | null;
  browserSeconds: number;
  time: string;
}

export interface Fitness {
  mean: number;
  perStage: number[];
}

export type EventKind =
  | "evolved"
  | "grew"
  | "stillborn"
  | "sleep"
  | "new-stage"
  | "paused"
  | "resumed"
  | "genome";

export interface LineageEvent {
  gen: number;
  time: string;
  event: EventKind;
  stage: number;
  stageName: string;
  arms: number | null;
  fitness: Fitness | null;
  report: Fitness | null;
  parentFitness: number | null;
  parentReport: number | null;
  outcome: string | null;
  reason: string | null;
  sample: string | null;
  merge: string | null;
  genomeExamB: number | null;
}

export interface Gate {
  phase: number;
  name: string;
  measure: string;
  threshold: string;
  latest: string | number | null;
  status: "pending" | "pass" | "fail";
}

export interface Lesson {
  name: string;
  chars: number;
  source: string;
  warmup: boolean;
}

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const int = (v: unknown): number | null => (Number.isInteger(v) && (v as number) >= 0 ? (v as number) : null);
const str = (v: unknown, max = 200): string | null => (typeof v === "string" ? v.slice(0, max) : null);

export function parseStatus(raw: unknown): Status | null {
  if (!isObj(raw)) return null;
  const gen = int(raw.gen);
  const sleeps = int(raw.sleeps);
  const stage = int(raw.stage);
  const arms = int(raw.arms);
  const params = int(raw.params);
  const awake = raw.awake === "L" || raw.awake === "R" ? raw.awake : null;
  if (gen === null || sleeps === null || stage === null || arms === null || params === null || awake === null)
    return null;
  const stages = Array.isArray(raw.stages)
    ? raw.stages.filter(isObj).map((s) => ({ name: str(s.name, 60) ?? "?", warmup: s.warmup === true }))
    : [];
  return {
    name: str(raw.name, 60) ?? "Octophin",
    gen,
    sleeps,
    awake,
    stage,
    stageName: str(raw.stageName, 60) ?? "?",
    stages,
    arms,
    params,
    examA: num(raw.examA),
    examB: num(raw.examB),
    feedOpen: raw.feedOpen === true,
    paused: raw.paused === true,
    pauseReason: str(raw.pauseReason, 60),
    browserSeconds: Math.min(600, Math.max(1, num(raw.browserSeconds) ?? 60)),
    time: str(raw.time, 40) ?? "",
  };
}

function parseFitness(v: unknown): Fitness | null {
  if (!isObj(v)) return null;
  const mean = num(v.mean);
  if (mean === null) return null;
  const perStage = Array.isArray(v.perStage) ? v.perStage.map((x) => num(x) ?? Number.NaN) : [];
  return { mean, perStage };
}

const KINDS: EventKind[] = [
  "evolved",
  "grew",
  "stillborn",
  "sleep",
  "new-stage",
  "paused",
  "resumed",
  "genome",
];

function mergeSummary(v: unknown): string | null {
  if (!isObj(v)) return null;
  const received = int(v.received);
  if (received === null || received === 0) return null;
  const arms = isObj(v.arms) ? Object.values(v.arms).filter(isObj) : [];
  const accepted = arms.filter((a) => a.accepted === true).length;
  // why updates did not make it: the exam gate's verdicts, then the relay checks' refusals
  const why = new Set<string>();
  for (const a of arms)
    if (a.accepted !== true && typeof a.reason === "string") why.add(a.reason.slice(0, 24));
  if (isObj(v.rejected)) for (const k of Object.keys(v.rejected)) why.add(k.slice(0, 24));
  const reasons = [...why].slice(0, 4).join(", ");
  return `${received} browser update${received === 1 ? "" : "s"}, ${accepted} arm${accepted === 1 ? "" : "s"} merged${reasons ? ` (${reasons})` : ""}`;
}

export function parseLineage(raw: unknown): LineageEvent[] {
  if (!isObj(raw) || !Array.isArray(raw.events)) return [];
  const out: LineageEvent[] = [];
  for (const e of raw.events.slice(-5000)) {
    if (!isObj(e)) continue;
    const gen = int(e.gen);
    const kind = KINDS.find((k) => k === e.event);
    if (gen === null || !kind) continue;
    out.push({
      gen,
      time: str(e.time, 40) ?? "",
      event: kind,
      stage: int(e.stage) ?? 0,
      stageName: str(e.stageName, 60) ?? "?",
      arms: int(e.arms),
      fitness: parseFitness(e.fitness),
      report: parseFitness(e.report),
      parentFitness: num(e.parentFitness),
      parentReport: num(e.parentReport),
      outcome: str(e.outcome, 40),
      reason: str(e.reason, 60),
      sample: str(e.sample, 400),
      merge: mergeSummary(e.browserMerge),
      genomeExamB: kind === "genome" ? num(e.examB) : null,
    });
  }
  return out;
}

export function parseGates(raw: unknown): Gate[] {
  if (!isObj(raw) || !Array.isArray(raw.gates)) return [];
  return raw.gates.filter(isObj).map((g) => {
    const latest = typeof g.latest === "number" || typeof g.latest === "string" ? g.latest : null;
    return {
      phase: int(g.phase) ?? 0,
      name: str(g.name, 80) ?? "?",
      measure: str(g.measure, 300) ?? "",
      threshold: str(g.threshold, 300) ?? "",
      latest: typeof latest === "string" ? latest.slice(0, 120) : latest,
      status: g.status === "pass" || g.status === "fail" ? g.status : "pending",
    };
  });
}

export function parseCurriculum(raw: unknown): Lesson[] {
  if (!isObj(raw) || !Array.isArray(raw.lessons)) return [];
  return raw.lessons.filter(isObj).map((l) => ({
    name: str(l.name, 60) ?? "?",
    chars: int(l.chars) ?? 0,
    source: str(l.source, 120) ?? "",
    warmup: l.warmup === true,
  }));
}

// x position of an event on the growth chart: day generations sit on integers,
// the night after generation g sits at g + 0.5.
export function eventX(e: LineageEvent): number {
  return e.event === "sleep" ? e.gen + 0.5 : e.gen;
}
