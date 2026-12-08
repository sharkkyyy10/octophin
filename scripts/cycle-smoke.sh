#!/usr/bin/env bash
# Runs one full creature cycle in a throwaway work folder, fast:
# two mutants -> selection -> browser-merge (no relay) -> sleep -> release package.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OCTOPHIN_WORK="$(mktemp -d)"
export OCTOPHIN_WORK
trap 'rm -rf "$OCTOPHIN_WORK"' EXIT
export EXAM_SEED="${EXAM_SEED:-smoke-test-key-not-secret-0123456789abcdef}"
export CI=""
node ci/check-data.mjs
node ci/evolve.mjs --seed 1 --seconds 4 --out "$OCTOPHIN_WORK/candidates"
node ci/evolve.mjs --seed 2 --seconds 4 --out "$OCTOPHIN_WORK/candidates"
node ci/select.mjs --candidates "$OCTOPHIN_WORK/candidates"
node ci/merge-updates.mjs
node ci/sleep.mjs --seconds 3
node ci/package-release.mjs --out "$OCTOPHIN_WORK/release"
for f in creature.bin lineage.json lesson.txt status.json NOTES.md; do
  [[ -f "$OCTOPHIN_WORK/release/$f" ]] || { echo "missing release file $f" >&2; exit 1; }
done
node -e '
const s = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"));
if (s.gen !== 1 || typeof s.examA !== "number" || s.feedOpen !== false) { console.error("unexpected status", s); process.exit(1); }
console.log("cycle smoke OK: gen", s.gen, "exam A", s.examA, "bpc, awake", s.awake);
' "$OCTOPHIN_WORK/release/status.json"
