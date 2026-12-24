#!/usr/bin/env bash
# Downloads the newest creature and lineage from the latest GitHub Release into work/.
# A repository with no release yet means the creature is unborn: work/ stays empty.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WORK="${OCTOPHIN_WORK:-work}"
mkdir -p "$WORK"
if gh release view --repo "$GITHUB_REPOSITORY" >/dev/null 2>&1; then
  gh release download --repo "$GITHUB_REPOSITORY" --pattern creature.bin --pattern lineage.json --dir "$WORK" --clobber
  # the genome species' archive, if this release has one
  gh release download --repo "$GITHUB_REPOSITORY" --pattern genome-archive.json --dir "$WORK" --clobber 2>/dev/null || true
  echo "downloaded the latest creature"
else
  echo "no release yet: the creature will be born in this cycle"
fi
