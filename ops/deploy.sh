#!/usr/bin/env bash
# Post-push deploy, run on the server after `git push server main` (see ~/code/liranattar/ops/deploy.sh).
# The push already updated this working tree (receive.denyCurrentBranch=updateInstead), so no git pull here.
# The database volume and data/ are never touched. Jobs (profile "jobs") pick up the new images on their next run.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export HEALTH_UID="$(id -u)" HEALTH_GID="$(id -g)"

mkdir -p secrets/web && chmod 700 secrets   # before compose, or docker creates the mount source as root
docker compose --profile jobs build        # app + analyst images (shared layers)
docker compose up -d db api web
docker compose ps
