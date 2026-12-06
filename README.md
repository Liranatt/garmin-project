# Garmin Health Intelligence

Personal health analytics pipeline for Garmin wearable data. It fetches daily metrics and activities from Garmin's official Personal API, stores them in PostgreSQL, computes statistical relationships between metrics with a deterministic correlation engine, and has AI agents (CrewAI + Google Gemini) interpret those results. A FastAPI backend exposes the data and a chat endpoint to a static website.

## Architecture

```
Garmin Personal API
        |
        v
  enhanced_fetcher.py  --->  PostgreSQL (daily_metrics, activities, ...)
        |                         |  or  data/*.csv + data/raw/ (--local)
        v                         v
  CorrelationEngine (9 benchmark windows) + Markov layer
        |
        v
  AI agents (CrewAI + Gemini; skipped if GOOGLE_API_KEY is unset)
        |
        v
  weekly_summaries / agent_recommendations  -->  FastAPI (src/api.py)
                                                      |
                                                      v
                              Website: garmin/index.html in the Portfolio repo
                              served at liranattar.dev/garmin
```

The pipeline is orchestrated by `src/weekly_sync.py` (through `src/pipeline/weekly_pipeline.py`).

## Quick start (Windows, PowerShell)

Prerequisites: Python 3.12, PostgreSQL (local or hosted), a Garmin Personal API key, and optionally a Google AI Studio key.

**1. Create a virtualenv at a short path.** psycopg2 fails to load its DLLs from very long paths, so keep the venv outside the repo:

```powershell
python -m venv C:\Users\<you>\.venvs\garmin-project
C:\Users\<you>\.venvs\garmin-project\Scripts\Activate.ps1
```

**2. Install dependencies** from the repo root:

```powershell
pip install -r requirements.txt
```

**3. Create `.env`** from the template and fill in placeholders with your own values:

```powershell
Copy-Item .env.example .env
notepad .env
```

Required variables (see `.env.example`):

- `GARMIN_TOKEN`: Personal API key, `GCDC_...`. Create it in Garmin Connect under Settings, Personal API. It expires after 30 days to 1 year; regenerate it when it is rejected.
- `POSTGRES_CONNECTION_STRING`: for example `postgresql://<user>:<password>@localhost:5432/<dbname>`. Optionally set `POSTGRES_SSLMODE` (default `prefer`).
- `GOOGLE_API_KEY`: optional. Without it the AI agent step is skipped and the rest of the pipeline still runs.
- `EMAIL_APP_PASSWORD`, `EMAIL_RECIPIENT`: optional. Without them the email step is skipped with a log warning.

**4. Set up a local PostgreSQL database** (one-time). The script creates the role and database named in `.env` and prompts for the `postgres` superuser password:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_local_db.ps1
```

**5. First backfill.** Run from `src/`:

```powershell
cd src
python weekly_sync.py --fetch --start 2026-01-01 --end 2026-12-04
```

**6. Daily run.** Full pipeline (fetch, correlations, AI analysis, save):

```powershell
python weekly_sync.py --days 2
```

To run without a database, add `--local` to the fetch. Data goes to `data/` (gitignored), then load it into PostgreSQL later:

```powershell
python weekly_sync.py --fetch --local --start 2026-01-01 --end 2026-12-04
cd ..
python scripts\import_local_csv.py
```

Tests (from the repo root):

```powershell
python -m pytest -q
```

## CLI reference

`src/weekly_sync.py` flags:

| Flag | Default | Effect |
|---|---|---|
| `--fetch` | off | Fetch only; skip correlations and AI analysis |
| `--analyze` | off | Analyze only; skip the Garmin fetch |
| `--days N` | 7 | Fetch the last N days (ignored when `--start` is given) |
| `--start YYYY-MM-DD` | none | Fetch start date; overrides `--days` |
| `--end YYYY-MM-DD` | today | Fetch end date |
| `--local` | off | Write CSV and raw JSON to `data/` instead of PostgreSQL; skips DB-only steps |
| `--bulk-import` | off | Run the bulk import automation (email and ZIP) before the pipeline |

Other scripts:

| Script | Purpose |
|---|---|
| `scripts/setup_local_db.ps1` | Create the project's PostgreSQL role and database from `.env` values |
| `scripts/import_local_csv.py` | Upsert `data/daily_metrics.csv` and `data/activities.csv` into the database (idempotent) |
| `scripts/db_check.py` | Database check script |
| `src/send_export_reminder.py` | Send the weekly Garmin export reminder email |

## Data source and authentication

Data comes from Garmin's official **Personal API** (`src/garmin_personal_api.py`). The client posts the API key to the token service, caches the short-lived JWT, and re-exchanges it once on a 401. Requests are throttled, retried on 429 and 5xx responses, and split into windows of at most 28 days.

The older email/password/MFA login (garth) is no longer used; garth is deprecated.

Not available from the Personal API: training readiness and training status. The `tr_*` columns in `daily_metrics` stay empty.

## Data model

Core tables (created idempotently by `src/base_schema.py` and `src/enhanced_schema.py`):

| Table | Contents |
|---|---|
| `daily_metrics` | One row per day: resting HR, HRV, sleep stages and score, stress, body battery, respiration, steps, intensity minutes, weight, hydration. Columns follow `DAILY_COLS` in `src/enhanced_fetcher.py`. |
| `activities` | One row per workout, keyed by `activity_id`: type, duration, distance, HR and HR zones, training load and effect, sets and reps |
| `body_battery_events` | Body battery events per day |
| `wellness_log` | Self-reported wellness entries |
| `nutrition_log` | Nutrition entries (meal logging is on the roadmap) |
| `personal_records`, `goals` | Records and targets |
| `matrix_summaries`, `correlation_results` | Stored correlation output |
| `agent_recommendations` | Parsed recommendations with target metrics and expected direction |
| `weekly_summaries` | Aggregated weekly stats and the AI insight text |
| `calendar_events`, `calendar_sync_state` | Cache of the owner's calendar, read from the study pipeline's `upcoming.json` (`src/schedule/`); past rows stay as history |
| `places` | Where the owner spends the day: calendar match terms, reachable training locations, travel minutes, home flag |
| `workout_debriefs` | One row per workout: the owner's answers (feeling, RPE, enjoyment, pain/notes, swim stroke split), the computed breakdown and the coach note (`src/coach/`) |

Activity columns are mapped from fetcher names to table names by `ACTIVITY_DB_MAP` in `src/enhanced_fetcher.py`.

## API

FastAPI app in `src/api.py`. Served locally with `uvicorn src.api:app`; the `Procfile` runs the same command for Heroku-style hosting.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health-check` | Liveness status for the website |
| GET | `/api/v1/snapshot/latest` | Latest daily metrics snapshot |
| GET | `/api/v1/metrics/history?days=N` | Daily metrics history for charts |
| GET | `/api/v1/workouts/progress?days=N` | Recent activities with classification |
| GET | `/api/v1/analytics/cross-effects` | Cross-metric results from the correlation engine |
| GET | `/api/v1/insights/latest` | Most recent AI insights |
| POST | `/api/v1/chat` | Submit a question; returns `{"job_id": "..."}` |
| GET | `/api/v1/chat/status/{job_id}` | Poll: `status` is `running`, `done` or `error`; `answer` holds the result when finished |
| GET | `/api/v1/admin/migration-audit` | Database schema migration status |

Coach endpoints (the dashboard's Home screen):

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/home/progress` | Trend weight vs the goal line, waist, key-lift e1RM per session, sessions per week vs `WEEKLY_SESSION_TARGET` and the streak |
| GET | `/api/v1/schedule/today`, `/schedule/day?date=`, `/schedule/week?start=` | The day's events from three sources (`source`: `google` = Google Calendar cache, `study` = the study pipeline's iCal feed of classes, exams, deadlines and the academic calendar, `mine` = entries typed into the site), the base place, and free slots inside `TRAINING_WINDOW` (default 07:00-20:00, at least 25 min) with the reachable training locations, minus travel. Deadlines and all-day items never block time |
| POST | `/api/v1/schedule/refresh` | Re-read the calendar file now (GETs also re-read it when the file changed) |
| GET, POST, PUT, DELETE | `/api/v1/schedule/events[/{id}]` | The owner's own calendar entries (work, plans; kind, place, notes, optional weekly repeat until a date); times are local Israel time |
| GET, POST, PUT, DELETE | `/api/v1/places[/{id}]` | Places and what is near each: `building_gym`, `home_bodyweight`, `big_gym`, `pool`, `building_pilates`, `outdoor_run` |
| GET | `/api/v1/workouts/templates`, `/workouts?start=&end=`, `/workouts/day?date=`, `/workouts/{id}` | Workouts the owner runs from the site; templates = the test sessions (back, legs, chest, arms + shoulders, running, swimming, mobility) |
| POST, PATCH, DELETE | `/api/v1/workouts[/{id}]` | Plan a session on a day (optionally from a training calendar entry), move it, finish (`status: done`) or skip it |
| PUT, DELETE | `/api/v1/workouts/{id}/items/{item}/sets/{n}` | One attempt of an item: weight / reps / time, done; extra exercises are items `x:<exercise_key>`. The best attempt of a test goes to `fitness_tests`. The owner's sets are the source of truth: once the workout is matched to its Garmin activity, `strength_sets_truth` replaces Garmin's set list (exercise names included); Garmin keeps HR and duration |
| GET | `/api/v1/performance` | The Performance view: key lifts, weekly hard sets per muscle group (10-20 band), adherence to committed training entries, weekly load (minutes, RPE x minutes), running efficiency, swim pace, resting HR vs its 28-day baseline, check-in sleep, weight/waist/protein, test results first vs latest |
| GET | `/api/v1/debriefs?status=pending` | Post-workout debriefs with their breakdown |
| POST | `/api/v1/debriefs/{id}/answer`, `/skip`, `/recompute`; `/api/v1/debriefs/scan` | Answer (feeling 1-5, RPE 1-10, enjoyment 1-5, notes, swim stroke split), skip, rebuild after the exact sets arrive, create debriefs for new workouts |

Chat runs as a background job. The chat agent tries a multi-agent crew first, then a single agent, then a deterministic answer from the database. The frontend field expectations are documented in `docs/frontend_integration_contract.md` (last verified 2026-03-01, so check it against the code before relying on it).

## Analytics

The correlation engine (`src/correlation_engine.py`) is deterministic. It computes results for nine benchmark windows ending at the reference date: the current week (Monday to reference date) and rolling windows of 7, 14, 21, 30, 60, 90, 180 and 365 days. The layers are Pearson correlations (same-day and lag-1), normality tests, AR(1) persistence, anomaly detection, conditioned AR(1), Markov state transitions with KL divergence (`src/analytics/markov_layer.py`), rolling-correlation stationarity, and multi-lag carryover. Results are reported per window, so you can see whether a relationship holds across periods or appears only in the short term.

The agents never compute statistics. They receive pre-computed results and interpret them. Five agents (statistical interpreter, health pattern analyst, performance and recovery, sleep and lifestyle, synthesizer) run as a CrewAI team. The synthesizer also reads past recommendations as long-term memory. Small samples are flagged as preliminary, for example Markov results with fewer than 20 transitions.

For the math and the design rationale, see:

- `CORRELATION_ENGINE_DEEP_DIVE.md`: layer-by-layer description, entry points, and open fixes (section 10)
- `why_the_math_mathing_and_why_agents_arent_hallucinating.md`: formulas, statistical tests, and guardrails

## Tests

```powershell
python -m pytest -q
```

363 tests pass (synthetic data only). They cover the Personal API client, the fetcher and upserts, the correlation math, the API contract, the weekly pipeline, the email notifier, agent tools, meals, onboarding, the schedule and free-slot math, debriefs and the home progress math. Tests that need PostgreSQL create a temporary schema and are skipped without a database. The integration tests in `tests/integration/` may need a database.

On Windows, a project folder with a very long path can make the venv's compiled modules fail to load ("The filename or extension is too long"). Map the folder to a drive letter and run from there: `subst K: <project folder>`, then `K:\.venv\Scripts\python.exe -m pytest -q`.

## Known limitations

- Training readiness and training status are not provided by the Personal API. The `tr_*` columns are empty.
- The Personal API key expires (30 days to 1 year). When it is rejected, the sync fails until you regenerate the key and update `GARMIN_TOKEN`.
- Today's row is synced at 06:00 UTC, so it holds only morning values. The agents are warned about this, but treat same-day numbers as incomplete.
- Correlations describe association, not cause. Short windows and small samples produce unstable results.
- Without `GOOGLE_API_KEY` the pipeline runs without AI insights, and `weekly_summaries` gets no new entry.
- `--local` mode skips the database, correlations and AI analysis. It only fetches and writes files.
- The website's data contract was last verified on 2026-03-01.

## Roadmap (planned, not built)

- Meal logging from photos, with an AI calorie and macro estimator. User-provided values override estimates.
- A training and nutrition plan agent (weight loss, higher protein), using activity details from Garmin such as strength sets, reps and heart rate.
- A redesigned website with Nutrition and Training plan sections.

## Deployment

- **Scheduled sync:** `.github/workflows/daily_sync.yml` runs daily at 06:00 UTC. It runs the tests, then `python weekly_sync.py --days 2` from `src/`. It needs these repository secrets:
  - `GARMIN_TOKEN`
  - `POSTGRES_CONNECTION_STRING`
  - `GOOGLE_API_KEY` (optional; AI step skipped without it)
  - `EMAIL_APP_PASSWORD`, `EMAIL_RECIPIENT` (optional)
- The database must be reachable from GitHub-hosted runners. A local PostgreSQL instance is not reachable from Actions, so use a hosted database for the scheduled sync.
- **Bulk import:** `.github/workflows/daily_bulk_import.yml` (02:00 UTC) polls the mailbox for the Garmin data export and imports it. It uses the email secrets (`EMAIL_IMAP_USER`, `EMAIL_APP_PASSWORD`, `EMAIL_RECIPIENT`, `GARMIN_EMAIL`) and the database secret.
- **Export reminder:** `.github/workflows/weekly_export_reminder.yml` (Sunday 08:00 UTC) sends the reminder email.
- **API:** `Procfile` defines `web: uvicorn src.api:app --host 0.0.0.0 --port $PORT`. The database URL is read from `POSTGRES_CONNECTION_STRING` or `DATABASE_URL`; `postgres://` is normalized to `postgresql://`.
- **Website:** `garmin/index.html` in the Portfolio repo, served at `liranattar.dev/garmin`.

Never commit `.env`. Keep all keys and connection strings in `.env` (local) or GitHub secrets (Actions).


## Server deployment

The whole stack runs on the home server (`liranserver.home`) with docker compose, as its own project `health`
(separate from the money and study projects). It brings its own PostgreSQL 18; nothing is installed on the host.

| Service | What it does | Port / profile |
| --- | --- | --- |
| `db` | postgres:18, volume `health_pgdata` | `127.0.0.1:5433` (debugging only) |
| `api` | FastAPI (`src.api:app`) | internal only |
| `web` | Caddy: serves `web/` (the dashboard), proxies `/api/*` and `/health-check` to `api`, 250 MB upload limit | `127.0.0.1:8098` |
| `sync` | Garmin collector: `weekly_sync.py --fetch --days 3`. The only service with `GARMIN_TOKEN` | profile `jobs` |
| `analyze` | `weekly_sync.py --analyze` (correlations, insights, email) | profile `jobs` |
| `meals` | `scripts/analyze_meals.py` in the analyst image (Claude Code CLI). Gets the DB and photos, not the Garmin key | profile `jobs` |
| `coach` | `python -m src.coach.debrief_agent` in the analyst image: coach notes for answered debriefs. DB only | profile `jobs` |
| `tunnel` | Cloudflare Tunnel (cloudflared) | profile `tunnel` |

Images: `health-app` (python 3.12, requirements without streamlit/pytest) and `health-analyst` (the app image plus
Node and `@anthropic-ai/claude-code`). The default is the **slim** image (`WITH_CREWAI=0`, no crewai): the AI insight
step is skipped with a log line, and everything else still runs. To enable the AI agents, build with
`WITH_CREWAI=1 docker compose --profile jobs build` (or set `WITH_CREWAI=1` in `.env` and rebuild); the full image is
about 1.8 GB.
Meal photos: `api` writes uploads to `data/photos` (read-write); `meals` gets only that folder, read-only, plus the
Claude login in `state/claude-home`. `MEAL_TZ`, `MEAL_MODEL` and `CLAUDE_BIN` come from `.env` (see `.env.example`).
Each service lists the `.env` variables it needs in `docker-compose.yml`; the database address is built there from
`HEALTH_DB_*`, so any old `POSTGRES_*` / `DATABASE_URL` in `.env` is ignored by the containers.
Calendar: the study pipeline on the same server already pulls the Google Calendar every night into
`~/study/cs/study-briefing/catalog/calendar/upcoming.json`. `api` mounts that folder read-only at `/study-calendar`
(set `STUDY_CALENDAR_DIR` in `.env` if it lives elsewhere); the health stack never downloads the calendar itself.

### First-time setup

```bash
git clone <repo> ~/health && cd ~/health
ops/setup.sh init        # secrets/ (700), data/, logs/, state/; .env with a random HEALTH_DB_PASSWORD
ops/setup.sh garmin      # paste GARMIN_TOKEN (hidden) into .env
ops/setup.sh google      # optional: GOOGLE_API_KEY for AI insights
ops/setup.sh claude      # meal analysis: Claude Code login (link + code) -> state/claude-home
                         #   or: ops/setup.sh claude-token  (CLAUDE_CODE_OAUTH_TOKEN -> secrets/claude.env)
ops/setup.sh up          # build, start db + api + web; dashboard at http://127.0.0.1:8098/
ops/setup.sh cron        # install the schedule
```

To move the existing data from the Windows PC, do `ops/migrate_from_local.md` before the first scheduled run.
Shell scripts need the execute bit: `chmod +x ops/*.sh` after cloning if git did not keep it.

### Deploy an update

```bash
ops/deploy.sh            # git pull --ff-only, build both images, up -d db api web
```

The database volume and `data/` are not touched. The one-shot jobs use the new images on their next run.

### Schedule (cron, server runs UTC)

`ops/install_cron.sh` (called by `ops/setup.sh cron`) replaces only its own lines in the crontab, so it can be re-run.
Each job is listed for both the summer and winter UTC offset and `nightly.sh --gate HH` lets only the run that falls on
the right Israel hour continue:

| Job | Israel time | Does |
| --- | --- | --- |
| `ops/nightly.sh morning` | daily 06:30 | `sync` (last 3 days), calendar refresh, debriefs for new workouts, then `analyze` without the email |
| `ops/nightly.sh pulse` | hourly 08:15-21:15 | `sync` (today), calendar refresh, debriefs for new workouts, coach notes for answered debriefs (Claude runs only when there is one) |
| `ops/nightly.sh meal-check` | every 5 min, 06:00-23:59 | meal-photo analysis minutes after upload (the api container has no Claude CLI, so "analyze now" on the site queues the meal for this job); silent and no Claude call when nothing waits |
| `ops/nightly.sh meals` | daily 22:30 | leftover meal-photo analysis, coach notes |
| `ops/nightly.sh weekly` | Sunday 07:00 | `sync` for 7 days, then `analyze` with the weekly email |
| `ops/calendar_pull.sh` | every 15 min, 06:00-23:59 | the study pipeline's Google Calendar pull (one copy of the calendar; the api re-reads it when it changes) |

Workouts planned on the site also go the other way: `/cal/<WORKOUT_FEED_TOKEN>.ics` (made by `ops/setup.sh feed-token`)
is an iCal feed Google Calendar subscribes to ("From URL"). Caddy serves that path without the site password, like the
study feed, so the token is the secret; the subscribe address is shown on the calendar page. Workouts that a Google
event already shows (planned from it, or on a day whose event names the session) are left out.

Every step runs even if an earlier one failed, under a `flock` (the pulse skips its hour quietly while another run
holds it). The calendar and debrief steps run inside the running `api` container. Run any mode by hand:
`ops/nightly.sh morning`.

### Logs

```bash
ls logs/                                   # <date>-morning.log, -pulse.log, -meals.log, -weekly.log (kept 60 days)
grep -l '!! step failed' logs/*.log        # which runs had a failing step
tail -n 40 logs/$(date +%F)-morning.log
docker compose logs --tail 50 api          # the api
cat data/pipeline_status.json              # last sync/analysis status
```

### Migrating data from the PC

See [ops/migrate_from_local.md](ops/migrate_from_local.md): `pg_dump` of the local `garmin` database, `scp`,
`pg_restore` into the compose `db`, plus `data/raw/fit` and `data/photos`.

### Reaching it from outside (Cloudflare Tunnel + site password)

Caddy listens on `127.0.0.1:8098` only. For remote access the stack has its own `tunnel` service, and the site has
a password of its own (the same scheme as the money and study sites):

1. `ops/setup.sh site-password`: username + password (hidden), stored only as a bcrypt hash in
   `secrets/web/site_auth`; Caddy then asks for it on every path, `/api` included.
2. Cloudflare > Networking > Tunnels: create a tunnel (pick **Docker** in the setup page, so the page shows no
   Windows/Mac install command to run by mistake), copy the command with the page's copy button.
3. On the server, `ops/setup.sh tunnel` and paste it there (hidden; the token is taken out of the command). It
   refuses to run before step 1, because the tunnel makes the site public. Never run Cloudflare's install command
   on another machine: that machine becomes a connector of the tunnel.
4. In the tunnel's Routes: a published application, `health.<your-domain>` → `http://web:80` (the DNS record is
   created automatically).

Live: `https://health.liranattar.dev` (linked from the "My apps" section of liranattar.dev). Cloudflare Access can
be put in front later; it needs the account's Zero Trust organisation set up first. Without the tunnel, reach the
dashboard with an SSH tunnel: `ssh -N -L 8098:127.0.0.1:8098 liranserver.home`, then `http://127.0.0.1:8098/`.

### Scheduling moved off GitHub Actions

`.github/workflows/daily_sync.yml` is now a `push` / `pull_request` test job (pytest, no secrets). The schedules were
removed from `daily_bulk_import.yml` and `weekly_export_reminder.yml` too (manual `workflow_dispatch` only). Nothing on the
server runs the bulk-import poller or the export reminder yet; add a `nightly.sh` mode for them if you still want them.
