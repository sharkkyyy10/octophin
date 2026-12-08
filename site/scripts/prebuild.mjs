// Writes the site's static data from committed sources:
//   data/manifest.json  -> public/data/curriculum.json (name, characters, source)
//   results/gates.json  -> public/data/gates.json
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = path.resolve(SITE, "..");
const OUT = path.join(SITE, "public", "data");

export function curriculumFrom(manifest) {
  return {
    lessons: manifest.stages.map((s) => ({
      name: s.name,
      chars: s.chars,
      source: s.source,
      warmup: !!s.warmup,
    })),
  };
}

export function gatesFrom(gates) {
  if (!gates || !Array.isArray(gates.gates)) throw new Error("results/gates.json must hold a gates array");
  return gates;
}

function main() {
  fs.mkdirSync(OUT, { recursive: true });
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "manifest.json"), "utf8"));
  fs.writeFileSync(
    path.join(OUT, "curriculum.json"),
    `${JSON.stringify(curriculumFrom(manifest), null, 1)}\n`,
  );
  const gates = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "gates.json"), "utf8"));
  fs.writeFileSync(path.join(OUT, "gates.json"), `${JSON.stringify(gatesFrom(gates), null, 1)}\n`);
  console.log("prebuild: wrote public/data/curriculum.json and public/data/gates.json");
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
