#!/usr/bin/env bash
# Publishes work/ as a GitHub Release (tag from work/tag.txt) and prunes old releases.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
node ci/package-release.mjs --out release
tag="$(cat "${OCTOPHIN_WORK:-work}/tag.txt")"
[[ "$tag" =~ ^gen-[0-9]+(-night-[0-9]+)?$ ]] || { echo "bad tag '$tag'" >&2; exit 1; }
gh release create "$tag" --repo "$GITHUB_REPOSITORY" --title "$tag" --notes-file release/NOTES.md --latest \
  release/creature.bin release/lineage.json release/lesson.txt release/status.json
node ci/prune-releases.mjs --keep 60
