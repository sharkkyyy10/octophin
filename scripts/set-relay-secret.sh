#!/usr/bin/env bash
# Stores RELAY_TOKEN as a secret on the deployed Worker (Cloudflare API, curl only), then
# proves the relay accepts it. Run it after EVERY deploy: a fresh upload may drop secrets.
#   set -a; . ../.env; set +a; bash scripts/set-relay-secret.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
die() { printf '\033[1;31m✖\033[0m %s\n' "$*" >&2; exit 1; }
log() { printf '\033[1;36m▸\033[0m %s\n' "$*"; }
[[ -n "${CLOUDFLARE_API_TOKEN:-}" ]] || die "CLOUDFLARE_API_TOKEN is not set"
[[ -n "${CLOUDFLARE_ACCOUNT_ID:-}" ]] || die "CLOUDFLARE_ACCOUNT_ID is not set"
[[ ${#RELAY_TOKEN} -ge 32 ]] 2>/dev/null || die "RELAY_TOKEN must be set and at least 32 characters"
# shellcheck disable=SC1091
. ./project.config
API="${CF_API_BASE:-https://api.cloudflare.com/client/v4}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
umask 077
printf 'Authorization: Bearer %s\n' "$CLOUDFLARE_API_TOKEN" > "$TMP/cf.h"
node -e 'process.stdout.write(JSON.stringify({ name: "RELAY_TOKEN", text: process.env.RELAY_TOKEN, type: "secret_text" }))' > "$TMP/body.json"
code="$(curl -sS -o "$TMP/resp.json" -w '%{http_code}' -X PUT "$API/accounts/$CLOUDFLARE_ACCOUNT_ID/workers/scripts/$PROJECT_NAME/secrets" \
  -H @"$TMP/cf.h" -H 'Content-Type: application/json' --data-binary @"$TMP/body.json")"
[[ "$code" == 200 ]] || die "setting the secret failed (HTTP $code): $(head -c 300 "$TMP/resp.json")"
log "RELAY_TOKEN stored on worker '$PROJECT_NAME'"
if [[ -n "${CF_SMOKE_URL:-}" ]]; then
  BASE="$CF_SMOKE_URL"
else
  sub="$(curl -sS -H @"$TMP/cf.h" "$API/accounts/$CLOUDFLARE_ACCOUNT_ID/workers/subdomain" | node -e 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{try{process.stdout.write(JSON.parse(s).result.subdomain||"")}catch{}})')"
  [[ -n "$sub" ]] || die "could not read the workers.dev subdomain"
  BASE="https://$PROJECT_NAME.$sub.workers.dev"
fi
printf 'Authorization: Bearer %s\n' "$RELAY_TOKEN" > "$TMP/relay.h"
for _ in 1 2 3 4 5 6; do
  code="$(curl -sS -o /dev/null -w '%{http_code}' -H @"$TMP/relay.h" "$BASE/api/updates" || true)"
  [[ "$code" == 200 ]] && { log "relay accepts the token at $BASE"; exit 0; }
  sleep 5
done
die "the relay did not accept the token (last HTTP $code)"
