#!/usr/bin/env bash
# One-time setup helpers for the server. You type the secrets; they never pass through Claude or the shell history.
#
#   ops/setup.sh init            create secrets/ (700), logs/, data/, state/; make .env with a random DB password
#   ops/setup.sh garmin          paste GARMIN_TOKEN (hidden) -> .env
#   ops/setup.sh google          paste GOOGLE_API_KEY (hidden, optional: AI insights) -> .env
#   ops/setup.sh claude          log Claude Code in with your subscription -> state/claude-home (meal analysis)
#   ops/setup.sh claude-token    alternative: paste CLAUDE_CODE_OAUTH_TOKEN (hidden) -> secrets/claude.env
#   ops/setup.sh site-password   the site's login (hidden) -> secrets/web/site_auth (bcrypt hash only); restarts web
#   ops/setup.sh tunnel          paste the Cloudflare Tunnel token (hidden) -> secrets/cloudflared.env, start the tunnel
#                                (refuses without site-password: the tunnel makes the site public)
#   ops/setup.sh feed-token      random WORKOUT_FEED_TOKEN -> .env (the workout calendar's secret name), restarts api;
#                                the subscribe address shows on the site's calendar page, never in a terminal
#   ops/setup.sh up              build and start db, api, web (127.0.0.1:8098)
#   ops/setup.sh cron            install the schedule
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export HEALTH_UID="$(id -u)" HEALTH_GID="$(id -g)"

ensure_dirs() {
  mkdir -p secrets/web state/claude-home logs data/photos data/raw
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
  site-password)
    ensure_dirs
    read -r -p "Site username [liran]: " user
    user="${user:-liran}"
    [[ "$user" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "letters, digits, . _ - only" >&2; exit 1; }
    read -r -s -p "Site password (hidden): " pw; echo
    read -r -s -p "Again: " pw2; echo
    [[ "$pw" == "$pw2" ]] || { echo "the two passwords differ" >&2; exit 1; }
    (( ${#pw} >= 10 )) || { echo "use at least 10 characters" >&2; exit 1; }
    hash="$(printf '%s\n' "$pw" | docker run --rm -i caddy:2.10.0-alpine caddy hash-password)"
    unset pw pw2
    [[ "$hash" == \$2* ]] || { echo "caddy hash-password failed" >&2; exit 1; }
    ( umask 077; printf 'basic_auth {\n\t%s %s\n}\n' "$user" "$hash" > secrets/web/site_auth.new )
    mv -f secrets/web/site_auth.new secrets/web/site_auth
    docker compose up -d --force-recreate web >/dev/null
    echo "Saved secrets/web/site_auth (a bcrypt hash; the password itself is not stored). web restarted."
    ;;
  tunnel)
    ensure_dirs
    [[ -s secrets/web/site_auth ]] || { echo "Set the site password first: ops/setup.sh site-password (the tunnel makes the site public)." >&2; exit 1; }
    tok="$(prompt_secret 'Paste the Cloudflare Tunnel token (or the whole install command)')"
    case "$tok" in *'*'*) echo "That is the masked text from the page (it has * in it): use the page's copy button." >&2; exit 1 ;; esac
    tok="$(printf '%s' "$tok" | grep -oE 'eyJ[A-Za-z0-9_=-]+' | head -1 || true)"
    (( ${#tok} >= 100 )) || { echo "No full token found in what was pasted (a real one is about 180 characters)." >&2; exit 1; }
    ( umask 077; printf "TUNNEL_TOKEN=%s\n" "$tok" > secrets/cloudflared.env )
    unset tok
    docker compose --profile tunnel up -d web tunnel
    sleep 5
    docker compose --profile tunnel logs --tail 5 tunnel 2>&1 | grep -iE "registered|error|failed" | sed 's/token=[^ ]*/token=<hidden>/' || true
    echo "Tunnel started. In Cloudflare: the tunnel's public hostname -> Service HTTP, URL web:80."
    ;;
  feed-token)
    ensure_dirs
    # a new token makes the old address stop working: re-subscribe in Google Calendar with the new one
    set_kv .env WORKOUT_FEED_TOKEN "$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
    docker compose up -d api >/dev/null
    echo "Saved WORKOUT_FEED_TOKEN to .env and restarted api. The address is on the site: calendar page, 'אימונים ביומן גוגל'."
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
    sed -n '2,15p' "$0"
    ;;
esac
