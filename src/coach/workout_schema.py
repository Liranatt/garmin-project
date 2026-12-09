"""Workouts the owner logs on the site, and the "source of truth" view for strength sets.

``workouts``      one planned/done workout: a date, a session template (``back``, ``legs``, ... see
                  ``coach.workouts``), optionally the calendar entry it was planned in and the Garmin activity it
                  was matched to afterwards.
``workout_sets``  what the owner ticks during the workout: per item (a test or an exercise) and attempt, weight,
                  reps or a value (seconds, cm), done or not.

``strength_sets_truth``: the owner's own logged sets win over Garmin's for any activity they logged; other
activities keep ``strength_sets_effective`` (exact Garmin Connect sets, else the watch's FIT sets). Same columns
as ``strength_sets_effective``. A logged set matched to the watch's recording of it (``watch_start``, see
``coach.watch_link``) takes that set's time, duration, HR and rest, and the sets follow the watch's order; an
unmatched one sorts right after the item's previous matched set (else at the end, in logging order) and has no
watch data.

Statements are split on semicolons, so none inside literals or comments.
"""
from __future__ import annotations

WORKOUT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workouts (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,
    session_key TEXT NOT NULL,
    schedule_event_id INTEGER,
    activity_id BIGINT,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'done', 'skipped')),
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    UNIQUE (date, session_key)
);

CREATE INDEX IF NOT EXISTS idx_workouts_date ON workouts (date);

CREATE TABLE IF NOT EXISTS workout_sets (
    id SERIAL PRIMARY KEY,
    workout_id INTEGER NOT NULL REFERENCES workouts(id) ON DELETE CASCADE,
    item_key TEXT NOT NULL,
    set_index INTEGER NOT NULL DEFAULT 1,
    unit TEXT,
    exercise TEXT,
    weight_kg DOUBLE PRECISION,
    reps INTEGER,
    value DOUBLE PRECISION,
    done BOOLEAN NOT NULL DEFAULT FALSE,
    note TEXT,
    logged_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (workout_id, item_key, set_index)
);

ALTER TABLE fitness_tests ADD COLUMN IF NOT EXISTS workout_id INTEGER;

ALTER TABLE workouts ADD COLUMN IF NOT EXISTS start_time TIME;

ALTER TABLE workouts ADD COLUMN IF NOT EXISTS calendar_uid TEXT;

ALTER TABLE workouts ADD COLUMN IF NOT EXISTS watch_filled_at TIMESTAMPTZ;

ALTER TABLE workout_sets ADD COLUMN IF NOT EXISTS source TEXT;

ALTER TABLE workout_sets ADD COLUMN IF NOT EXISTS watch_start TIMESTAMP
"""

TRUTH_VIEW_SQL = """
CREATE OR REPLACE VIEW strength_sets_truth AS
SELECT e.activity_id, e.set_index, e.set_type, e.start_time, e.duration_sec, e.reps, e.weight_kg,
       e.is_bodyweight, e.probability, e.category, e.exercise_name, e.exercise, e.is_warmup,
       e.hr_avg, e.hr_max, e.hr_min, e.hr_end, e.rest_sec, e.hr_recovery, e.volume_kg, e.est_1rm_kg, e.source
FROM strength_sets_effective e
WHERE NOT EXISTS (
    SELECT 1 FROM workout_sets s JOIN workouts w ON w.id = s.workout_id
    WHERE w.activity_id = e.activity_id AND s.done AND s.exercise IS NOT NULL AND s.reps > 0
)
UNION ALL
SELECT s.activity_id,
       (ROW_NUMBER() OVER (PARTITION BY s.activity_id ORDER BY s.anchor_at NULLS LAST,
                           CASE WHEN s.anchor_at IS NULL THEN s.logged_at END, s.set_index, s.id))::integer,
       'active'::text, COALESCE(s.watch_start, (s.logged_at AT TIME ZONE 'UTC')), m.duration_sec::double precision,
       s.reps, s.weight_kg, (s.weight_kg IS NULL OR s.weight_kg = 0), NULL::double precision,
       'MANUAL'::text, s.exercise, LOWER(s.exercise), FALSE,
       m.hr_avg::double precision, m.hr_max::integer, m.hr_min::integer, m.hr_end::integer,
       m.rest_sec::double precision, m.hr_recovery::integer,
       CASE WHEN s.reps > 0 AND s.weight_kg > 0 THEN ROUND((s.reps * s.weight_kg)::numeric, 1)::double precision END,
       CASE WHEN s.weight_kg > 0 AND s.reps = 1 THEN ROUND(s.weight_kg::numeric, 1)::double precision
            WHEN s.weight_kg > 0 AND s.reps BETWEEN 2 AND 12
                 THEN ROUND((s.weight_kg * (1 + s.reps / 30.0))::numeric, 1)::double precision END,
       'manual'::text
FROM (
    SELECT s.*, w.activity_id,
           COALESCE(s.watch_start,
                    (SELECT MAX(p.watch_start) FROM workout_sets p
                     WHERE p.workout_id = s.workout_id AND p.item_key = s.item_key AND p.set_index < s.set_index)
                   ) AS anchor_at
    FROM workout_sets s JOIN workouts w ON w.id = s.workout_id
    WHERE s.done AND w.activity_id IS NOT NULL AND s.exercise IS NOT NULL AND s.reps > 0
) s
LEFT JOIN LATERAL (
    SELECT e.duration_sec, e.hr_avg, e.hr_max, e.hr_min, e.hr_end, e.rest_sec, e.hr_recovery
    FROM strength_sets_effective e
    WHERE e.activity_id = s.activity_id AND s.watch_start IS NOT NULL
      AND e.start_time BETWEEN s.watch_start - INTERVAL '5 seconds' AND s.watch_start + INTERVAL '5 seconds'
    ORDER BY ABS(EXTRACT(EPOCH FROM (e.start_time - s.watch_start))) LIMIT 1
) m ON TRUE
"""


def ensure_workout_schema(cur) -> None:
    """Create the workout tables (idempotent). Needs ``fitness_tests`` (onboarding schema) first."""
    for stmt in WORKOUT_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)


# "Does this table/view exist in the CURRENT schema?" (not anywhere on the search path: a test schema must not pick
# up public's objects, and in production the current schema is public anyway).
EXISTS_HERE_SQL = "SELECT to_regclass(format('%%I.%%I', current_schema(), %s)) IS NOT NULL AS ok"


def exists_here(cur, name: str) -> bool:
    cur.execute(EXISTS_HERE_SQL, (name,))
    row = cur.fetchone()
    return bool(row["ok"] if isinstance(row, dict) else row[0])


def ensure_truth_view(cur) -> bool:
    """(Re)create ``strength_sets_truth`` when ``strength_sets_effective`` exists. Returns whether it did."""
    if not exists_here(cur, "strength_sets_effective"):
        return False
    cur.execute(TRUTH_VIEW_SQL)
    return True


def sets_view(cur) -> str:
    """The view strength readers should use: the truth view when present, else the effective one."""
    return "strength_sets_truth" if exists_here(cur, "strength_sets_truth") else "strength_sets_effective"
