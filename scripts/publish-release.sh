#!/usr/bin/env bash
# Publishes work/ as a GitHub Release (tag from work/tag.txt) and prunes old releases.
# A paused creature is not re-released under a new tag: its latest release is refreshed in place.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
W="${OCTOPHIN_WORK:-work}"
node ci/package-release.mjs --out release
assets=(release/creature.bin release/lineage.json release/status.json)
# GitHub refuses empty assets; lesson.txt is empty while feeding is closed (warm-up, pause).
if [[ -s release/lesson.txt ]]; then assets+=(release/lesson.txt); fi
if [[ -s release/genome-archive.json ]]; then assets+=(release/genome-archive.json); fi
if [[ -f "$W/republish" ]]; then
  tag="$(gh release view --repo "$GITHUB_REPOSITORY" --json tagName -q .tagName)"
  gh release upload "$tag" --repo "$GITHUB_REPOSITORY" --clobber "${assets[@]}"
  echo "paused: refreshed $tag in place"
  exit 0
fi
tag="$(cat "$W/tag.txt")"
[[ "$tag" =~ ^gen-[0-9]+(-night-[0-9]+)?$ ]] || { echo "bad tag '$tag'" >&2; exit 1; }
gh release create "$tag" --repo "$GITHUB_REPOSITORY" --title "$tag" --notes-file release/NOTES.md --latest "${assets[@]}"
node ci/prune-releases.mjs --keep 60
