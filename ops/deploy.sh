#!/usr/bin/env bash
# Update the running stack from git. Run on the server: ops/deploy.sh
# The database volume and data/ are never touched. Jobs (profile "jobs") pick up the new images on their next run.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export HEALTH_UID="$(id -u)" HEALTH_GID="$(id -g)"

git pull --ff-only
mkdir -p secrets/web && chmod 700 secrets   # before compose, or docker creates the mount source as root
docker compose --profile jobs build        # app + analyst images (shared layers)
docker compose up -d db api web
docker compose ps
