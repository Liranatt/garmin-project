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

123 tests pass. They cover the Personal API client, the fetcher and upserts, the correlation math, the API contract, the weekly pipeline, the email notifier, and agent tools. The integration tests in `tests/integration/` may need a database.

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
