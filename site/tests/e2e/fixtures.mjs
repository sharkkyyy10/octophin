// Builds the e2e fixtures: a real creature from newCreature(), and a status and lineage
// shaped like the ones ci/package-release.mjs and ci/select.mjs write.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const FIXTURES = path.join(HERE, ".fixtures");
export const XSS = "<img src=x onerror=alert(1)>";

export async function build() {
  const B = await import("../../../brain/brain.js");
  const C = await import("../../../ci/common.mjs");
  fs.mkdirSync(FIXTURES, { recursive: true });
  const creature = C.newCreature();
  creature.meta.gen = 6;
  creature.meta.stage = 1;
  creature.meta.sleeps = 1;
  fs.writeFileSync(path.join(FIXTURES, "creature.bin"), B.serializeCreature(creature));
  const params = creature.hemis.L.params.length;
  const score = (mean, perStage) => ({ exam: "A", mean, perStage });
  const events = [];
  for (let g = 1; g <= 6; g++) {
    const a = 5.2 - g * 0.4;
    events.push({
      gen: g,
      time: `2026-12-0${g}T01:17:00Z`,
      event: g === 3 ? "grew" : g === 5 ? "stillborn" : "evolved",
      stage: g < 4 ? 0 : 1,
      stageName: g < 4 ? "seed" : g === 6 ? XSS : "alice",
      hemisphere: "L",
      arms: 3,
      params,
      fitness: score(a, g < 4 ? [a] : [a + 0.1, a]),
      report: score(a + 0.02, g < 4 ? [a + 0.02] : [a + 0.12, a + 0.02]),
      parentFitness: a + 0.4,
      parentReport: a + 0.42,
      sample: g === 6 ? XSS : "The creature",
    });
    if (g === 3) events.push({ gen: 3, time: "x", event: "new-stage", stage: 1, stageName: "alice" });
    if (g === 4)
      events.push({
        gen: 4,
        time: "x",
        event: "sleep",
        outcome: "woke-kept",
        stage: 1,
        stageName: "alice",
        fitness: score(a, [a + 0.1, a]),
        report: score(a + 0.02, [a + 0.12, a + 0.02]),
      });
  }
  const base = {
    name: "Octophin",
    gen: 6,
    sleeps: 1,
    awake: "L",
    stage: 1,
    stageName: "alice",
    stages: [
      { name: "seed", warmup: true },
      { name: "alice", warmup: false },
    ],
    arms: 3,
    params,
    examA: 2.8,
    examB: 2.82,
    feedOpen: true,
    browserSeconds: 60,
    time: "2026-12-06T01:20:00Z",
  };
  fs.writeFileSync(path.join(FIXTURES, "status.json"), JSON.stringify(base));
  fs.writeFileSync(
    path.join(FIXTURES, "status-warmup.json"),
    JSON.stringify({ ...base, stage: 0, stageName: "seed", feedOpen: false }),
  );
  fs.writeFileSync(path.join(FIXTURES, "status-paused.json"), JSON.stringify({ ...base, paused: true }));
  fs.writeFileSync(path.join(FIXTURES, "lineage.json"), JSON.stringify({ events }));
  const r = B.rng(4);
  const words = ["sea", "arm", "night", "wave", "tide", "moon"];
  fs.writeFileSync(
    path.join(FIXTURES, "lesson.txt"),
    Array.from({ length: 6000 }, () => words[Math.floor(r() * words.length)]).join(" "),
  );
}
