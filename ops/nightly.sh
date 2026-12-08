#!/usr/bin/env bash
# Scheduled jobs of the health stack. Every step runs even if an earlier one failed; a failed step leaves
# "!! step failed: <name>" in the log. Log: logs/<date>-<mode>.log (project root).
#
#   ops/nightly.sh morning   sync (Garmin, last 3 days) -> calendar -> debriefs -> analyze (no email)
#   ops/nightly.sh pulse     daytime, hourly: sync today -> calendar -> debriefs for new workouts -> coach notes
#   ops/nightly.sh meals     meal-photo analysis, the day's new foods into the food list, coach notes (Claude Code
#                            in the analyst containers)
#   ops/nightly.sh meal-check  every few minutes: analyze meals waiting since upload; silent (no log) when none wait
#   ops/nightly.sh weekly    sync 7 days (fills gaps) -> analyze with the weekly email
#   ops/nightly.sh <mode> --gate HH         cron: continue only at HH o'clock Israel time
#   ops/nightly.sh <mode> --between HH HH   cron: continue only from the first to the second hour (inclusive)
#                            Both handle summer/winter time without timezone support in cron (see install_cron.sh).
#   ops/nightly.sh <mode>    real run right now
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

MODE="${1:-}"
case "$MODE" in morning|pulse|meals|meal-check|weekly) ;; *) sed -n '2,14p' "$0"; exit 2 ;; esac
HOUR="$(TZ=Asia/Jerusalem date +%H)"
case "${2:-}" in
  --gate)    [[ "$HOUR" == "${3:?--gate needs an hour, e.g. 06}" ]] || exit 0 ;;
  --between) (( 10#$HOUR >= 10#${3:?--between needs two hours} && 10#$HOUR <= 10#${4:?--between needs two hours} )) || exit 0 ;;
esac

export HEALTH_UID="$(id -u)" HEALTH_GID="$(id -g)"
export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
mkdir -p logs data/photos state/claude-home secrets/web

DAY="$(TZ=Asia/Jerusalem date +%F)"
LOG="logs/${DAY}-${MODE}.log"

if [[ "$MODE" == meal-check ]]; then  # cheap check first, so a quiet run writes nothing and starts no container
  PENDING="$(docker compose exec -T api python -c 'from src.nutrition import db
with db.cursor() as cur:
    cur.execute("SELECT COUNT(*) AS n FROM meals WHERE status = %s", ("pending",))
    print(cur.fetchone()["n"])' 2>/dev/null | tr -dc 0-9)"
  (( ${PENDING:-0} > 0 )) || exit 0
fi

exec 9>/tmp/health-nightly.lock
if ! flock -n 9; then
  # the hourly pulse and the meal check simply wait for their next turn when a longer run is going on
  [[ "$MODE" == pulse || "$MODE" == meal-check ]] && exit 0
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
in_api() { docker compose exec -T api "$@"; }   # DB-only steps run inside the running api container
claude_ready() { [[ -s secrets/claude.env || -n "$(ls -A state/claude-home 2>/dev/null)" ]]; }
coach_notes() {  # Claude writes notes only for debriefs the owner answered; nothing to do = no Claude call
  if claude_ready; then step "coach notes" dc run --rm -T coach
  else echo "!! step failed: coach notes (Claude is not logged in: run ops/setup.sh claude)"; FAILED+=("coach notes"); fi
}

# the database has to be up for every mode (the jobs also wait for it to be healthy)
step "db up" docker compose up -d db api

case "$MODE" in
  morning)
    step sync     dc run --rm -T sync
    step calendar in_api python -m src.schedule.calendar_source
    step debriefs in_api python -m src.coach.debriefs scan
    # no email on the daily run (empty password = skipped): the weekly run sends it
    step analyze  dc run --rm -T -e EMAIL_APP_PASSWORD= analyze
    ;;
  pulse)
    step "sync 1d" dc run --rm -T sync python src/weekly_sync.py --fetch --days 1
    step calendar  in_api python -m src.schedule.calendar_source
    step debriefs  in_api python -m src.coach.debriefs scan --days 2
    coach_notes
    ;;
  meals|meal-check)
    echo "-- meals waiting: ${PENDING:-?}"
    if claude_ready; then
      step meals dc run --rm -T meals
      # new foods from the day's meals into the food list; Claude only when an item is not in the list already
      [[ "$MODE" == meals ]] && step "food list" dc run --rm -T meals python -m src.nutrition.learn
    else
      echo "!! step failed: meals (Claude is not logged in: run ops/setup.sh claude)"; FAILED+=("meals")
    fi
    [[ "$MODE" == meals ]] && coach_notes
    ;;
  weekly)
    step "sync 7d" dc run --rm -T sync python src/weekly_sync.py --fetch --days 7
    step analyze   dc run --rm -T analyze
    ;;
esac

find logs -name '*.log' -mtime +60 -delete
echo "=== $(date -Is) done; failed: ${FAILED[*]:-none}"
(( ${#FAILED[@]} == 0 ))
