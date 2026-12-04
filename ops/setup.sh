#!/usr/bin/env bash
# One-time setup helpers for the server. You type the secrets; they never pass through Claude or the shell history.
#
#   ops/setup.sh init            create secrets/ (700), logs/, data/, state/; make .env with a random DB password
#   ops/setup.sh garmin          paste GARMIN_TOKEN (hidden) -> .env
#   ops/setup.sh google          paste GOOGLE_API_KEY (hidden, optional: AI insights) -> .env
#   ops/setup.sh claude          log Claude Code in with your subscription -> state/claude-home (meal analysis)
#   ops/setup.sh claude-token    alternative: paste CLAUDE_CODE_OAUTH_TOKEN (hidden) -> secrets/claude.env
#   ops/setup.sh tunnel          paste the Cloudflare Tunnel token (hidden) -> secrets/cloudflared.env, start the tunnel
#   ops/setup.sh up              build and start db, api, web (127.0.0.1:8098)
#   ops/setup.sh cron            install the schedule
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export HEALTH_UID="$(id -u)" HEALTH_GID="$(id -g)"

ensure_dirs() {
  mkdir -p secrets state/claude-home logs data/photos data/raw
  chmod 700 secrets
}

# set_kv <file> <VAR> <value>: replaces or appends VAR='value' (the value goes through the environment, not argv).
set_kv() {
  local file="$1" var="$2" tmp
  export KV_VALUE="$3"
  [[ -f "$file" ]] || install -m 600 /dev/null "$file"
  tmp="$(mktemp "$(dirname "$file")/.kv.XXXXXX")"
  if grep -q "^$var=" "$file"; then
    awk -v v="$var" 'index($0, v "=") == 1 {print v "=\047" ENVIRON["KV_VALUE"] "\047"; next} {print}' "$file" > "$tmp"
  else
    cat "$file" > "$tmp"
    [[ -z "$(tail -c1 "$tmp")" ]] || echo >> "$tmp"
    printf "%s='%s'\n" "$var" "$KV_VALUE" >> "$tmp"
  fi
  chmod 600 "$tmp" && mv "$tmp" "$file"
  unset KV_VALUE
}

# prompt_secret <prompt>: prints the value without whitespace; nothing is shown on screen
prompt_secret() {
  local v
  read -rsp "$1 (not shown): " v; echo >&2
  v="$(printf '%s' "$v" | tr -d '[:space:]')"
  [[ -n "$v" ]] || { echo "Empty. Nothing was saved." >&2; exit 1; }
  printf '%s' "$v"
}

case "${1:-}" in
  init)
    ensure_dirs
    if [[ ! -f .env ]]; then
      if [[ -f .env.example ]]; then install -m 600 .env.example .env; else install -m 600 /dev/null .env; fi
    fi
    chmod 600 .env
    if ! grep -q "^HEALTH_DB_PASSWORD=" .env; then
      # hex only: it goes into a postgresql:// URL unescaped
      set_kv .env HEALTH_DB_PASSWORD "$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
      echo "Generated HEALTH_DB_PASSWORD in .env. It is fixed once the db volume exists: changing it later needs ALTER USER."
    fi
    echo "Next: ops/setup.sh garmin, then ops/setup.sh up"
    ;;
  garmin)
    ensure_dirs
    set_kv .env GARMIN_TOKEN "$(prompt_secret 'Paste the Garmin Personal API key')"
    echo "Saved GARMIN_TOKEN to .env (mode 600)."
    ;;
  google)
    ensure_dirs
    set_kv .env GOOGLE_API_KEY "$(prompt_secret 'Paste the Google (Gemini) API key')"
    echo "Saved GOOGLE_API_KEY to .env."
    ;;
  claude)
    # A regular login, stored in state/claude-home and refreshed by every run. A CLAUDE_CODE_OAUTH_TOKEN in
    # secrets/claude.env would override it, so that file goes.
    ensure_dirs
    rm -f secrets/claude.env
    docker compose --profile jobs build meals
    echo "A link will appear: open it, approve, and paste the code back here."
    docker compose --profile jobs run --rm meals claude auth login --claudeai
    ;;
  claude-token)
    ensure_dirs
    ( umask 077; printf "CLAUDE_CODE_OAUTH_TOKEN=%s\n" "$(prompt_secret 'Paste CLAUDE_CODE_OAUTH_TOKEN')" > secrets/claude.env )
    echo "Saved secrets/claude.env."
    ;;
  tunnel)
    ensure_dirs
    ( umask 077; printf "TUNNEL_TOKEN=%s\n" "$(prompt_secret 'Paste the Cloudflare Tunnel token')" > secrets/cloudflared.env )
    docker compose --profile tunnel up -d web tunnel
    echo "Tunnel started. In Cloudflare (Zero Trust > Networks > Tunnels) set the public hostname to http://web:80."
    ;;
  up)
    ensure_dirs
    docker compose --profile jobs build
    docker compose up -d db api web
    docker compose ps
    echo "Dashboard on the server: http://127.0.0.1:8098/"
    ;;
  cron)
    "$(dirname "$(readlink -f "$0")")/install_cron.sh"
    ;;
  *)
    sed -n '2,12p' "$0"
    ;;
esac
