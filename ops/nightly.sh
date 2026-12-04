#!/usr/bin/env bash
# Scheduled jobs of the health stack. Every step runs even if an earlier one failed; a failed step leaves
# "!! step failed: <name>" in the log. Log: logs/<date>-<mode>.log (project root).
#
#   ops/nightly.sh morning   sync (Garmin, last 3 days) -> analyze (correlations + insights; no email)
#   ops/nightly.sh meals     meal-photo analysis (Claude Code in the analyst container)
#   ops/nightly.sh weekly    sync 7 days (fills gaps) -> analyze with the weekly email
#   ops/nightly.sh <mode> --gate HH
#                            what cron runs: continues only if it is HH o'clock in Israel, which handles summer/winter
#                            time without timezone support in cron (see install_cron.sh).
#   ops/nightly.sh <mode>    real run right now
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

MODE="${1:-}"
case "$MODE" in morning|meals|weekly) ;; *) sed -n '2,12p' "$0"; exit 2 ;; esac
if [[ "${2:-}" == "--gate" ]]; then
  [[ "$(TZ=Asia/Jerusalem date +%H)" == "${3:?--gate needs an hour, e.g. 06}" ]] || exit 0
fi

export HEALTH_UID="$(id -u)" HEALTH_GID="$(id -g)"
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
mkdir -p logs data/photos state/claude-home secrets

DAY="$(TZ=Asia/Jerusalem date +%F)"
LOG="logs/${DAY}-${MODE}.log"

exec 9>/tmp/health-nightly.lock
if ! flock -n 9; then
  echo "$(date '+%F %T') another health run holds /tmp/health-nightly.lock; not starting ($MODE)" >> "$LOG"
  exit 1
fi
exec >>"$LOG" 2>&1 </dev/null
echo "=== $(date -Is) start $MODE"

FAILED=()
step() {  # step <name> <command...>
  local name="$1" t0=$SECONDS rc=0
  shift
  echo "== $(date -Is) $name"
  "$@" || rc=$?
  if (( rc != 0 )); then echo "!! step failed: $name (exit $rc)"; FAILED+=("$name"); fi
  echo "-- $name: $((SECONDS - t0))s"
}
dc() { docker compose --profile jobs "$@"; }

# the database has to be up for every mode (the jobs also wait for it to be healthy)
step "db up" docker compose up -d db api web

case "$MODE" in
  morning)
    step sync    dc run --rm -T sync
    # no email on the daily run (empty password = skipped): the weekly run sends it
    step analyze dc run --rm -T -e EMAIL_APP_PASSWORD= analyze
    ;;
  meals)
    if [[ -s secrets/claude.env || -n "$(ls -A state/claude-home 2>/dev/null)" ]]; then
      step meals dc run --rm -T meals
    else
      echo "!! step failed: meals (Claude is not logged in: run ops/setup.sh claude)"; FAILED+=("meals")
    fi
    ;;
  weekly)
    step "sync 7d" dc run --rm -T sync python src/weekly_sync.py --fetch --days 7
    step analyze   dc run --rm -T analyze
    ;;
esac

find logs -name '*.log' -mtime +60 -delete
echo "=== $(date -Is) done; failed: ${FAILED[*]:-none}"
(( ${#FAILED[@]} == 0 ))
