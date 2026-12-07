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
| Dashboard | `web/index.html` single page. Home (coach first screen: debriefs, today's schedule + free slots, ski-prep video, nutrition to-dos, progress, compact KPIs), Training, Nutrition, Plan (week placeholder + Places editor), Trends, Lab (old Patterns), Start here (nav only while onboarding is incomplete). Ask is hidden (CrewAI+Gemini backend disabled). Served at `/ui/` by the API locally; by Caddy on the server. |
| Schedule (WS2) | `src/schedule/` + `src/routes/schedule.py`: reads the study pipeline's `upcoming.json` (never pulls the calendar itself), caches `calendar_events`, `places` table, free slots inside 07:00–20:00 ≥ 25 min with reachable locations minus travel; today's slots carry `past`/`remaining_min`. |
| Calendar (2026-12-05) | Calendar view in the site (phone agenda, desktop week grid). Three sources merged per day: Google (`calendar_events`), the study pipeline's iCal feed (`study_feed.py`: classes, exams, deadlines, academic calendar, read from `~/study/site/cal/*.ics` mounted at `/study-feed`), and the owner's own entries (`schedule_events`, optional weekly repeat; `own_events.py`). Deadlines/all-day never block. |
| Public access | https://health.liranattar.dev — own Cloudflare tunnel `health` (server connector, route → `http://web:80`) + Caddy basic auth (`ops/setup.sh site-password`). liranattar.dev (Portfolio repo, GitHub Pages) has a "My apps" section linking Health / Money / Study. |
| Site (2026-12-06) | Hebrew RTL throughout; Google-style week calendar; Google Calendar pulled every 15 min via the study script (`ops/calendar_pull.sh`), only calendars in `CALENDAR_INCLUDE` count (other people's shared calendars stay out). Lab removed → **Performance** view (`/api/v1/performance`); Trends trimmed to resting HR, steps, weight, check-in sleep. |
| Workout log | `src/coach/workouts.py`, `src/routes/workouts.py`, `workout_schema.py`. Sessions = the first test workouts (`onboarding.TEST_SESSIONS`/`TEST_CATALOGUE`: back, legs, chest, arms+shoulders, run, swim, mobility, Hebrew instructions + rep-max protocol). A training calendar entry picks its workout; the site shows each as a collapsible bookmark with checkboxes, weight/reps/time, attempts and extra exercises (`x:<exercise>`). **The owner's log is the source of truth** (owner's rule): once matched to the Garmin activity (debrief scan), `strength_sets_truth` replaces Garmin's whole set list incl. exercise names; Garmin keeps HR/duration. Best attempt of a test → `fitness_tests`. |
| Debriefs (WS5) | `src/coach/debriefs.py` (breakdown per kind, vs previous session; exact vs pre-edit FIT flag, refreshed when exact sets arrive), `src/coach/debrief_agent.py` (Claude CLI, no tools, Hebrew coach note ≤120 words), `src/routes/debriefs.py`. |
| Progress (WS3) | `src/routes/home.py` `GET /api/v1/home/progress`: gap-aware trend weight vs the profile's goal line, needed vs actual rate (flag above 1%/week), waist, key-lift e1RM per session, sessions/week vs `WEEKLY_SESSION_TARGET` + streak. |
| Server packaging | `Dockerfile` (app + analyst with Claude CLI), `docker-compose.yml` (project `health`, web on 127.0.0.1:8098, study calendar folder mounted read-only into `api`, `coach` job), `ops/` (setup, deploy, nightly with Israel-time gates incl. the hourly daytime `pulse`, cron install, migration guide). |
| Tests | `python -m pytest -q` — 375 passing (synthetic data only). On Windows with this long folder path run from a `subst` drive (see README → Tests). |

Timeline (owner's decision 2026-12-05): **everything starts 2026-12-06** — profile
`start_date`, `DEBRIEF_START_DATE`, daily weight + evening meal photos; body photos once a week and
tape measurements (incl. waist and neck) once every two weeks (owner, 2026-12-07; never in the daily check-in). First
the owner fills the calendar for the week (work hours themselves; classes/exams/Google come
in automatically); once the week is visible, workouts are placed and made routine. The ski
routine (when/how, which video) is decided with the owner — the daily video rotation was
removed. Food-observation baseline ~2 weeks from 12-06 before any diet change; goal date and
ski trip end of February (dates in the intake answers).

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
sync (06:30), pulse (hourly 08:15–21:15), meal-check (every 5 min), meals (22:30) and weekly (Sun 07:00) jobs, logs
under `logs/`. Check that `~/study/cs/study-briefing/catalog/calendar/upcoming.json` exists
(study `setup.sh calendar`) so `api` sees it at `/study-calendar`; set `DEBRIEF_START_DATE`
to the go-live date in `.env`.
- **Status 2026-12-05: deployed** at `~/health` on the server. Local DB restored (row
  counts matched), `data/raw` copied, Garmin key + `DEBRIEF_START_DATE` in `.env`, Claude
  logged in (`state/claude-home`), cron installed, first morning run clean. The code was
  copied with `git bundle` (origin still points at GitHub), so until the commits are pushed
  `ops/deploy.sh` (git pull from GitHub) has nothing new to pull: push first, or ship a
  bundle again (`git bundle create x.bundle <server-head>..main`, then
  `git pull --ff-only x.bundle main` + `docker compose --profile jobs build` + `up -d`).
  Viewing: https://health.liranattar.dev (site password; see README → Reaching it from
  outside). The server checkout has `core.fileMode false` (scripts are chmod +x there).
  The PC may still have a stray "Cloudflared" Windows service from a mistaken install of a
  deleted tunnel's command (harmless, token dead); uninstall it from an admin prompt.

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
- **Status 2026-12-05: built** (see §2). Left: the owner enters their places in Plan →
  Places (names, the words their calendar uses for each, what is near, travel minutes,
  home); live check once deployed. The study job pulls the calendar only at 03:30, so
  events added during the day show up the next morning; if that matters, add more calendar
  pulls to the study cron (study repo, `server/nightly.sh`), never a second puller here.
  A timed event without an end blocks nothing (Google always exports an end).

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
- **Status 2026-12-05: built** (see §2). The ski-prep video rotates daily through §6
  until the owner picks; "Planned session" is a placeholder until WS4. Ask is hidden, not
  rewired.

### WS4 — Coach engine (weekly plan)
- **Owner's process (2026-12-05):** the owner fills the calendar with the week (work; classes/
  exams/Google arrive by themselves), then enters the training times they commit to (kind
  "training"), assigns each the session to run, and logs it on the site. First the four test
  sessions; swim/run/pilates at times the owner picks. Review everything with the owner after
  the first week of data. Plan workouts later reuse the same workout log (new templates).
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
- **Status 2026-12-05: built** (see §2). The morning and hourly pulse jobs create
  debriefs; the `coach` job writes the note after the owner answers. A note written on
  pre-edit FIT sets says it is provisional and is cleared + rewritten once
  `scripts/load_exact_sets.py` brings the exact sets. Left: email/podcast mention (WS6),
  and the exact-set pull for new workouts still needs the owner's browser.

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
- Google Calendar refreshes the subscribed workout feed on its own schedule (often hours), so a newly
  planned workout reaches Google late. Instant two-way sync would need Google Calendar API write access
  (an OAuth client the owner sets up); the study pipeline only has the read-only secret iCal address.
- Lag-1 screening doesn't control y(t-1); CTL/TSB need a burn-in mask; wear-time rule
  could use stress-duration minutes (see the Opus review notes in git history).
- ~4% of strength sets stay "unknown"; some Garmin subtype codes have placeholder names
  (`src/fit_activity.py` `_EXTRA_EXERCISES`).
- `run_sql_query` should run as a read-only DB role.
- Weight only reaches the DB when the sync job runs (now hourly during the day via `pulse`).
- The api container has no Claude CLI. Meals: "analyze now" answers `deferred` and the
  `meal-check` cron (every 5 min) analyzes them, so nothing waits for the night. Coach notes
  run from `pulse` / `meals`. Claude use on the server: Sonnet (`MEAL_MODEL`,
  `DEBRIEF_MODEL`), one call per meal and per answered debrief; the morning/weekly
  `analyze` is statistics only (Gemini agents off without `GOOGLE_API_KEY`).
- Deploys: `ops/*.sh` are mode 100755 in git; a pull that rewrote nightly.sh once left it
  non-executable for cron.
- The meal analyzer's advisory lock is database-wide: two test runs against the same DB at
  the same time make meal tests flaky. Run one pytest at a time.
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
