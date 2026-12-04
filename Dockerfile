# syntax=docker/dockerfile:1
# Two targets from one file (docker-compose.yml picks them):
#   app      python 3.12 + requirements.txt, without the dev/UI extras. Runs api, sync, analyze.
#   analyst  app + Node + Claude Code CLI. Runs the meal-photo analysis (scripts/analyze_meals.py calls `claude`).
#
# SLIM image by default (WITH_CREWAI=0): crewai (~1 GB of dependencies) is left out. The pipeline then skips the
# AI step with a log line (no crewai, or no GOOGLE_API_KEY); fetch, correlations, migrations and email still run.
# The AI insights (src/enhanced_agents.py, /api agent endpoints) need crewai, so to enable them build the full image:
#   WITH_CREWAI=1 docker compose --profile jobs build        (or set WITH_CREWAI=1 in .env, then rebuild)
# streamlit and pytest are never installed in the image (not used at runtime).

FROM python:3.12-slim AS app
ARG WITH_CREWAI=0
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Jerusalem \
    HOME=/tmp
RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN set -eu; \
    EXCLUDE='^(streamlit|pytest|crewai)'; \
    [ "$WITH_CREWAI" = "1" ] && EXCLUDE='^(streamlit|pytest)'; \
    grep -viE "$EXCLUDE" requirements.txt > /tmp/requirements.server.txt; \
    pip install -r /tmp/requirements.server.txt
COPY src ./src
COPY scripts ./scripts
# data/ (CSV, raw JSON/FIT, photos) is a bind mount, never baked in.
ENV PHOTOS_DIR=/app/data/photos
CMD ["python", "src/weekly_sync.py", "--help"]


FROM app AS analyst
ARG CLAUDE_CODE_VERSION=latest
# Node from the official image (no curl|bash), then the Claude Code CLI.
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22-bookworm-slim /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN apt-get update \
 && apt-get install -y --no-install-recommends libstdc++6 git ripgrep procps \
 && rm -rf /var/lib/apt/lists/* \
 && ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
 && npm cache clean --force
ENV DISABLE_AUTOUPDATER=1 \
    DISABLE_TELEMETRY=1 \
    DISABLE_ERROR_REPORTING=1 \
    HOME=/home/node
RUN mkdir -p /home/node && chmod 777 /home/node
