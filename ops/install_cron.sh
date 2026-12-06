#!/usr/bin/env bash
# Installs (or refreshes) the health crontab lines. Idempotent: lines marked "# health-stack" (and older lines
# that run this project's nightly.sh) are replaced, every other line is left alone.
#
# The server's cron runs in UTC, so each job is listed twice (summer and winter offset) and nightly.sh --gate
# lets only the run that falls on the wanted Israel hour continue:
#   morning  06:30 Israel  ->  03:30 and 04:30 UTC
#   meals    22:30 Israel  ->  19:30 and 20:30 UTC
#   weekly   Sunday 07:00  ->  04:00 and 05:00 UTC, Sundays
#   pulse    every hour at :15, kept to 08:15-21:15 Israel by --between (new workouts get their debrief
#            within the hour; skipped quietly while a longer run holds the lock)
#   calendar every 15 minutes, 06:00-23:59 Israel: the study pipeline's Google Calendar pull (ops/calendar_pull.sh)
#   meal-check every 5 minutes, 06:00-23:59 Israel: meal photos are analyzed minutes after upload, so the 22:30
#            meals run only catches leftovers (no Claude call when nothing waits)
# Other projects: money 04:00/05:00 UTC, study 01:30 UTC. The weekly run shares 04:00/05:00 with money;
# separate compose projects, so that is fine (the flock is per project too).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
N="$(pwd)/ops/nightly.sh"
C="$(pwd)/ops/calendar_pull.sh"
MARK="# health-stack"

NEW="30 3,4 * * * $N morning --gate 06 $MARK
30 19,20 * * * $N meals --gate 22 $MARK
0 4,5 * * 0 $N weekly --gate 07 $MARK
15 * * * * $N pulse --between 08 21 $MARK
*/15 * * * * $C --between 06 23 $MARK
*/5 * * * * $N meal-check --between 06 23 $MARK"

( crontab -l 2>/dev/null | grep -vF "$MARK" | grep -vF "$N" || true; echo "$NEW" ) | crontab -
echo "Installed:"
echo "$NEW"
