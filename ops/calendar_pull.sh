#!/usr/bin/env bash
# Refreshes the owner's Google Calendar file more often than the study pipeline's nightly run, so edits made in
# Google Calendar reach the health calendar within ~15 minutes (plus Google's own delay in updating the secret
# iCal address). It runs the STUDY pipeline's calendar_pull.py (its venv, its secrets): there is still only one
# copy of the calendar, ~/study/cs/study-briefing/catalog/calendar/upcoming.json, which the health api re-reads
# when the file changes. Read-only towards Google. Log: logs/<date>-calendar.log.
#
#   ops/calendar_pull.sh                    pull now
#   ops/calendar_pull.sh --between HH HH    cron: only from the first to the second Israel hour (inclusive)
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

if [[ "${1:-}" == "--between" ]]; then
  h="$(TZ=Asia/Jerusalem date +%H)"
  (( 10#$h >= 10#${2:?two hours} && 10#$h <= 10#${3:?two hours} )) || exit 0
fi

STUDY="${STUDY_HOME:-$HOME/study}"
P="$STUDY/cs/study-briefing"
PY="$STUDY/venv/bin/python"
mkdir -p logs
LOG="logs/$(TZ=Asia/Jerusalem date +%F)-calendar.log"
[[ -x "$PY" && -f "$P/calendar_pull.py" ]] || { echo "$(date -Is) no study pipeline at $P" >> "$LOG"; exit 0; }

exec 8>/tmp/health-calendar-pull.lock
flock -n 8 || exit 0
{
  echo "== $(date -Is)"
  ( cd "$P" && STUDY_SECRETS="$STUDY/secrets" TZ=Asia/Jerusalem "$PY" -X utf8 calendar_pull.py 2>&1 | tail -n 3 )
} >> "$LOG" 2>&1
find logs -name '*-calendar.log' -mtime +14 -delete
