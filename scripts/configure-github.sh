#!/usr/bin/env bash
# One-time GitHub setup for the creature's workflows (needs the gh CLI, logged in as the owner):
#   * repository secrets EXAM_SEED and RELAY_TOKEN, repository variable RELAY_URL
#   * fork pull requests from outside contributors need approval before any workflow runs,
#     so strangers can never run code on volunteer machines
#   set -a; . ../.env; set +a; bash scripts/configure-github.sh https://octophin.<sub>.workers.dev
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
die() { printf '\033[1;31m✖\033[0m %s\n' "$*" >&2; exit 1; }
log() { printf '\033[1;36m▸\033[0m %s\n' "$*"; }
RELAY_URL="${1:?usage: configure-github.sh <relay base URL>}"
command -v gh >/dev/null || die "the gh CLI is required: https://cli.github.com"
[[ ${#EXAM_SEED} -ge 32 ]] 2>/dev/null || die "EXAM_SEED must be set and at least 32 characters"
[[ ${#RELAY_TOKEN} -ge 32 ]] 2>/dev/null || die "RELAY_TOKEN must be set and at least 32 characters"
# shellcheck disable=SC1091
. ./project.config
REPO="${GH_OWNER:-sharkkyyy10}/$PROJECT_NAME"
printf '%s' "$EXAM_SEED" | gh secret set EXAM_SEED --repo "$REPO" >/dev/null
printf '%s' "$RELAY_TOKEN" | gh secret set RELAY_TOKEN --repo "$REPO" >/dev/null
gh variable set RELAY_URL --repo "$REPO" --body "${RELAY_URL%/}" >/dev/null
log "secrets EXAM_SEED, RELAY_TOKEN and variable RELAY_URL set on $REPO"
if gh api -X PUT "repos/$REPO/actions/permissions/fork-pr-contributor-approval" -f approval_policy=all_external_contributors >/dev/null 2>&1; then
  log "fork pull requests from outside contributors now need approval before workflows run"
else
  printf '\033[1;33m!\033[0m could not set the fork approval policy by API. Set it by hand: Settings > Actions > General >\n  "Require approval for all external contributors".\n'
fi
gh secret list --repo "$REPO" | grep -q '^EXAM_SEED' || die "EXAM_SEED is not listed on $REPO"
gh secret list --repo "$REPO" | grep -q '^RELAY_TOKEN' || die "RELAY_TOKEN is not listed on $REPO"
log "GitHub is configured"
