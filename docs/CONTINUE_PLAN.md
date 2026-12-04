# Continue plan — personal trainer + diet coach platform

Handoff written 2026-12-04 for the next agent. Read this first, then `README.md`
(setup, server deployment) and `docs/HEALTH_PLATFORM_PLAN.md` if it exists locally
(it is intentionally not in git).

## 1. Product vision (owner's words, condensed)

The Garmin page becomes the owner's **personal trainer + diet coach**, where all of
their health data is tracked. The **first thing they see** is: progress toward the goal,
**today's schedule** (classes/work + the planned workout + meals/check-in to-dos), then
details. It works **in sync with the money page and the study page** (same home server,
same calendar, both already have email access). Together the three sites keep the
owner on top of everything important in their life.

Hard requirements:
- **Calendar = iCal on the home server** (the study pipeline already pulls it). The owner
  fills it with what they can commit to, including **where they work from**. Workouts are
  placed only into free slots, using what is **near them** at that time.
- **Training locations** (enum): `building_gym` (gym in their building), `home_bodyweight`
  (bodyweight only, **no accessories**), `big_gym`, `pool`, `building_pilates`
  (pilates in their building). Outdoor running also exists.
- **Training window 07:00–20:00.** Nothing outside it; avoid training close to sleep.
- **Session length**: focused 25–30 min supersets on busy days, **max 60 min** on free days.
- **After every workout** an agent asks: how do you feel, how hard was it, and gives a
  **breakdown** of the session. The whole debrief process is agent-driven.
- **A podcast**, like the study and money pipelines have.
- Leave the owner's relationship out of every feature.

Coaching rules (the owner was explicit — see memory `coach-intake-first`):
- Never prescribe from Garmin data alone. Use the intake questionnaire
  (`coach_intake` table), the fitness-test week (`fitness_tests`), the calendar and the
  owner's preferences. Adherence and enjoyment beat "optimal".
- Known preferences: likes supersets, lots of bodyweight work, dynamic leg exercises,
  swims only with friends and for fun (~25% each stroke; the watch mislabels strokes),
  wants more pilates, flexibility and varied sessions, and a **daily 5–10 min morning
  ski-prep video** before a February ski trip. Run context varies (after a workout?
  tired? time of day?) — ask, don't assume.
- Garmin strength logs are accurate **only after the owner's in-app edits**. The original FIT
  file is the watch's pre-edit recording (matched the edited sets in 1 of 49 sessions), so the
  truth is Garmin Connect's `exerciseSets` (pulled via the owner's browser for now; see
  `scripts/load_exact_sets.py`, view `strength_sets_effective`). New workouts need that pull.
- Dumbbell weights are logged as the **total of both dumbbells**; "overhead press" is the
  standing barbell military press.

## 2. Current state (all on `main`)

| Area | Status |
|---|---|
| Garmin ingest | Personal API key (`GARMIN_TOKEN`, valid ~1 year). Daily metrics, activities, original FIT files per activity, strength sets with per-set HR (`strength_sets`). |
| Storage | PostgreSQL. Locally: Windows PG18 db `garmin`. Server: compose `db` service (not deployed yet). |
| Analytics | Honest stats engine (non-wear masking, FDR, n_eff, training load CTL/ATL/ACWR, hypothesis models with HAC errors, permutation-tested Markov/KL). |
| Meals | Batch photo upload → Claude Code CLI dietitian (`scripts/analyze_meals.py`), editable/locked items, daily totals vs `user_profile` targets, daily check-in. |
| Onboarding | "Start here": Hebrew intake (32 questions, `coach_intake`), 6+2 body-photo pose slots, tape measurements, fitness-test checklist, pending banner on Today. |
| Dashboard | `web/index.html` single page (views: Start here, Today, Trends, Training, Patterns, Ask, Nutrition, Training plan). Served at `/ui/` by the API locally; by Caddy on the server. |
| Server packaging | `Dockerfile` (app + analyst with Claude CLI), `docker-compose.yml` (project `health`, web on 127.0.0.1:8098), `ops/` (setup, deploy, nightly with Israel-time gates, cron install, migration guide). |
| Tests | `python -m pytest -q` — 272 passing (synthetic data only). |

Timeline: food-observation baseline 2026-12-05 → 2026-12-18 (no diet changes), calorie
target set from logged intake vs trend weight, plan starts ~2026-12-19, goal date end of
February, ski trip in February (dates in the intake answers).

## 3. Ground rules for the next agent

- **Repo is PUBLIC.** No personal numbers, photos, answers, schedules or locations in
  code, tests, fixtures or docs. Personal values live in the DB (`user_profile`,
  `coach_intake`, `body_*`, `fitness_tests`, `meals*`) and `data/` (gitignored).
- **Secrets** only in `.env` / server `secrets/` (mode 700). Never print them.
- **Model split** (owner's request): Haiku for mechanical work, Sonnet for features and
  research, Opus only for hard reasoning (stats/plan logic review). Run independent parts
  as parallel subagents; verify their results yourself before reporting.
- Owner declined backups. Security (Cloudflare Access in front of the tunnel) is the
  owner's call — **do not start the `tunnel` profile** until they set it up.
- Claude runs on the server via the Claude Code CLI with the subscription login, inside
  the `analyst` container, with an explicit tool allowlist (`--permission-mode dontAsk`).
  Never `--dangerously-skip-permissions`.
- Commit to `main` is allowed by the owner; keep commits scoped and tested.

## 4. Workstreams (in order)

### WS1 — Deploy to the home server (needs owner on home Wi-Fi)
`ops/setup.sh init|garmin|claude|up|cron`, then `ops/migrate_from_local.md`
(pg_dump local `garmin` db → compose db; copy `data/raw/fit`, `data/photos`).
Done when: `http://127.0.0.1:8098/` on the server shows live data, cron runs morning
sync (06:30), meals (22:30) and weekly (Sun 07:00) jobs, logs under `logs/`.

### WS2 — iCal schedule + location-aware availability
- Find how the study pipeline reads the iCal on the server
  (`study-briefing/calendar_feed.py`, `calendar_pull.py`, `server/`); reuse that source —
  do not create a second copy of the calendar.
- Tables: `calendar_events` (cache: start, end, title, location, source uid),
  `places` (name → available `locations[]`, travel minutes) — the owner tells you which
  places they work from and what is near each.
- Availability = gaps ≥ 25 min inside 07:00–20:00, minus travel, labelled with the
  locations reachable from where they are at that time.
- Endpoints: `GET /api/v1/schedule/today`, `GET /api/v1/schedule/week`.
- Plan output can be published back as an iCal feed the owner subscribes to.

### WS3 — Dashboard restructure (coach home first)
- New first screen: **Progress** (trend weight vs goal line, waist, key-lift e1RM,
  adherence streak) + **Today** (calendar events, the planned session with location and
  duration, morning ski-prep video, meals logged / check-in status, post-workout debrief
  prompt).
- Audit every existing section and keep only what serves coaching. Starting opinion:
  keep compact KPIs (resting HR, steps, subjective sleep, weight trend); keep Training
  (strength sessions, runs, swims); keep Nutrition; Training plan becomes core;
  **Patterns** (correlation deep dive, Markov, formulas) → move to a secondary "Lab"
  view or drop; **Ask** chat uses CrewAI+Gemini (disabled) → rewire to Claude or remove;
  hide "Start here" once onboarding is complete. Training readiness no longer exists.
- Keep the design system; mobile-first (owner uses a phone).

### WS4 — Coach engine (weekly plan)
- Inputs: intake answers, test results, calendar availability + locations, Garmin load
  and recovery (resting HR, HRV only when worn at night, subjective sleep), meal log.
- Output: schema-validated weekly plan JSON stored in `training_plans`, rendered on the
  site and exported to iCal: per day the slot, location, duration (25–30 / ≤60 min),
  session (exercises × sets × reps × load / run / swim / pilates / mobility), ski-prep video.
- Rules: each muscle ~2×/week, compounds heavy 5–8 reps, accessories 8–15, supersets for
  short slots, bodyweight versions for `home_bodyweight`, swim sessions anchored to
  friends' swim times from the calendar, deload week 5, re-test week 10, adapt weekly
  from debriefs (RPE, enjoyment, misses).
- Nutrition: after the baseline, kcal target = estimated TDEE (logged intake vs
  trend weight) − deficit; protein target in `user_profile`; weekly ±150–200 kcal
  adjustments only; guardrails (floor, max rate, stop on pain/illness).
- Build with Sonnet; have Opus review the plan logic once.

### WS5 — Post-workout debrief agent
- Trigger: the sync job sees a new activity → create a `workout_debriefs` row (pending).
- Ask (site card, optionally email/podcast mention): feeling 1–5, hardness RPE 1–10,
  enjoyment 1–5, pain/notes, and for swims the stroke split.
- Agent breakdown: strength = sets/volume vs last time, top sets, est. 1RM, HR per set,
  rest; runs = pace/HR/cadence vs history; swims = distance, pace, rests.
- Store answers + breakdown; feed WS4.

### WS6 — Health podcast
Reuse the study (`podcast_generate.py`, `podcast_tts.py`) and money (`produce`
container: TTS + Drive upload via rclone) pipelines. Daily morning episode: yesterday
(training, food, sleep), today's schedule and session, one coaching focus; weekly
progress episode. Same delivery channel as the other podcasts.

### WS7 — One platform with money + study
Shared portal page (tabs Health / Money / Study), shared calendar source, later one
Caddy + one tunnel behind Cloudflare Access. Keep repos and containers separate.

### WS8 — Baselines
Process the owner's baseline body photos + tape measurements (US Navy estimate + visual
range; report ranges, not false precision), the test-week results, and set re-test dates.

## 5. Known issues / backlog
- Lag-1 screening doesn't control y(t-1); CTL/TSB need a burn-in mask; wear-time rule
  could use stress-duration minutes (see the Opus review notes in git history).
- ~4% of strength sets stay "unknown"; some Garmin subtype codes have placeholder names
  (`src/fit_activity.py` `_EXTRA_EXERCISES`).
- `run_sql_query` should run as a read-only DB role.
- Weight only reaches the DB when the sync job runs.
- Portfolio repo `garmin/index.html` (public page) has an unpushed redesign; the private
  dashboard is `web/` here. Decide with the owner what the public page should show.

## 6. Ski-prep videos (verified to exist; pick with the owner after the intake)
| Video | Length | Focus |
|---|---|---|
| https://www.youtube.com/watch?v=GlXqERvdTaM | 4:27 | squats |
| https://www.youtube.com/watch?v=hRYe24R0TAs | 4:36 | knee stability, balance |
| https://www.youtube.com/watch?v=iNRMOY0YF50 | 2:21 | strength + balance |
| https://www.youtube.com/watch?v=qvlf1pq9gXU | 0:46 | wall sit |
| https://www.youtube.com/watch?v=GKVovgiq0Mw | 0:44 | lateral jumps |
| https://www.youtube.com/watch?v=Mc-kAjA383Y | 10:42 | hip mobility |
| https://www.youtube.com/watch?v=PdocnI5B54I | 10:00 | ankle mobility |
| https://www.youtube.com/watch?v=vXQecGpR5dY | 11:29 | hip mobility |
