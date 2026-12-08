"""
Base schema bootstrap
=====================
Idempotent ``CREATE TABLE IF NOT EXISTS`` for the two core tables the whole
project reads/writes: ``daily_metrics`` and ``activities`` (plus the
``body_battery_events`` table referenced by the agents).  Supplementary tables
live in ``enhanced_schema.py`` / ``correlation_engine.py``.

``daily_metrics`` columns mirror ``enhanced_fetcher.DAILY_COLS`` plus the
columns added by the old bulk merge.  ``activities`` uses the
column names the API / correlation engine / agents query
(``activity_name``, ``activity_type``, ``duration_sec``, ``distance_m`` ...);
``enhanced_fetcher.ACTIVITY_DB_MAP`` translates the fetcher's CSV columns to them.
"""
from __future__ import annotations

try:
    from .enhanced_fetcher import DAILY_COLS
except ImportError:  # pragma: no cover - top-level import style (src/ on sys.path)
    from enhanced_fetcher import DAILY_COLS

_TEXT = {"hrv_status", "sleep_score_qualifier", "tr_level"}
_TIMESTAMP = {"sleep_start_local", "sleep_end_local"}
_INT = {
    "resting_hr", "max_hr", "min_hr", "rest_stress_sec", "low_stress_sec", "medium_stress_sec",
    "high_stress_sec", "sleep_seconds", "deep_sleep_sec", "light_sleep_sec", "rem_sleep_sec",
    "awake_sleep_sec", "sleep_score", "awake_count", "body_battery_change", "total_steps",
    "step_goal", "bb_charged", "bb_drained", "bb_peak", "bb_low", "moderate_intensity_min",
    "vigorous_intensity_min", "intensity_goal", "training_readiness", "weight_grams",
    "kcal_total", "kcal_resting", "kcal_active",
}

# Columns added by the old bulk merge (kept here so a fresh DB has them too).
MERGE_DAILY_COLS = [
    "vo2_max_running", "vo2_max_cycling", "vo2_max_running_delta", "race_time_5k", "race_time_10k",
    "race_time_half", "race_time_5k_delta", "daily_load_acute", "daily_load_chronic", "acwr",
    "heat_acclimation_pct", "altitude_acclimation", "cycling_aerobic_endurance",
    "cycling_anaerobic_capacity",
]


def _daily_col_sql(col: str) -> str:
    if col == "date":
        return "date DATE PRIMARY KEY"
    if col in _TEXT:
        return f"{col} TEXT"
    if col in _TIMESTAMP:
        return f"{col} TIMESTAMP"
    if col in _INT:
        return f"{col} INTEGER"
    return f"{col} DOUBLE PRECISION"


_DAILY_DEFS = [_daily_col_sql(c) for c in DAILY_COLS] + [f"{c} DOUBLE PRECISION" for c in MERGE_DAILY_COLS]

# Per-set strength data parsed from FIT files (see fit_activity.py).  Rows are
# keyed (activity_id, set_index); activity_id references activities logically
# (no hard FK so sets can be backfilled before/independently of the activity row).
STRENGTH_SETS_SQL = """CREATE TABLE IF NOT EXISTS strength_sets (
    activity_id BIGINT NOT NULL,
    set_index INTEGER NOT NULL,
    set_type TEXT,
    start_time TIMESTAMP,
    duration_sec DOUBLE PRECISION,
    reps INTEGER,
    weight_kg DOUBLE PRECISION,
    category_code INTEGER,
    category_name TEXT,
    subtype_code INTEGER,
    exercise_name TEXT,
    candidate_categories JSONB,
    hr_avg DOUBLE PRECISION,
    hr_max INTEGER,
    hr_min INTEGER,
    hr_end INTEGER,
    hr_recovery INTEGER,
    volume_kg DOUBLE PRECISION,
    est_1rm_kg DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (activity_id, set_index)
);

CREATE INDEX IF NOT EXISTS idx_strength_sets_exercise ON strength_sets(exercise_name, activity_id);

CREATE TABLE IF NOT EXISTS strength_exercise_summary (
    activity_id BIGINT NOT NULL,
    category TEXT NOT NULL,
    sub_category TEXT NOT NULL DEFAULT '',
    sets INTEGER,
    reps INTEGER,
    max_weight_kg DOUBLE PRECISION,
    volume_kg DOUBLE PRECISION,
    duration_sec DOUBLE PRECISION,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (activity_id, category, sub_category)
)
"""


# Exact (post-edit) sets pulled from Garmin Connect; FIT ``strength_sets`` keeps the pre-edit watch
# values.  ``strength_sets_effective`` = exact label/reps/weight + FIT per-set HR/rest/duration joined
# by start time (+-5 s), falling back to FIT-only rows for activities without exact data.
# One row per ACTIVE set; no semicolons inside (the bootstrap splits on ";").
STRENGTH_EXACT_SQL = """CREATE TABLE IF NOT EXISTS strength_sets_exact (
    activity_id BIGINT NOT NULL,
    set_order INTEGER NOT NULL,
    start_time_utc TIMESTAMP,
    category TEXT,
    exercise_name TEXT,
    reps INTEGER,
    weight_kg DOUBLE PRECISION,
    is_bodyweight BOOLEAN NOT NULL DEFAULT FALSE,
    duration_sec DOUBLE PRECISION,
    probability DOUBLE PRECISION,
    source TEXT NOT NULL DEFAULT 'garmin_connect_web',
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (activity_id, set_order)
);

CREATE OR REPLACE VIEW strength_sets_effective AS
SELECT e.activity_id, e.set_order AS set_index, 'active'::text AS set_type,
       e.start_time_utc AS start_time,
       COALESCE(f.duration_sec, e.duration_sec) AS duration_sec,
       e.reps, e.weight_kg, e.is_bodyweight, e.probability,
       UPPER(e.category) AS category, e.exercise_name,
       LOWER(COALESCE(NULLIF(e.exercise_name, ''), e.category, 'unknown')) AS exercise,
       (UPPER(COALESCE(e.category, '')) = 'WARM_UP') AS is_warmup,
       f.hr_avg, f.hr_max, f.hr_min, f.hr_end,
       r.duration_sec AS rest_sec, r.hr_recovery,
       CASE WHEN e.reps > 0 AND e.weight_kg > 0 THEN ROUND((e.reps * e.weight_kg)::numeric, 1)::double precision END AS volume_kg,
       CASE WHEN e.weight_kg > 0 AND e.reps = 1 THEN ROUND(e.weight_kg::numeric, 1)::double precision
            WHEN e.weight_kg > 0 AND e.reps BETWEEN 2 AND 12 THEN ROUND((e.weight_kg * (1 + e.reps / 30.0))::numeric, 1)::double precision END AS est_1rm_kg,
       'exact'::text AS source
FROM strength_sets_exact e
LEFT JOIN LATERAL (
    SELECT ff.* FROM strength_sets ff
    WHERE ff.activity_id = e.activity_id AND ff.set_type = 'active' AND e.start_time_utc IS NOT NULL
      AND ff.start_time BETWEEN e.start_time_utc - INTERVAL '5 seconds' AND e.start_time_utc + INTERVAL '5 seconds'
    ORDER BY ABS(EXTRACT(EPOCH FROM (ff.start_time - e.start_time_utc))) LIMIT 1
) f ON TRUE
LEFT JOIN strength_sets r ON r.activity_id = f.activity_id AND r.set_index = f.set_index + 1 AND r.set_type = 'rest'
UNION ALL
SELECT f.activity_id, f.set_index, 'active'::text, f.start_time, f.duration_sec, f.reps, f.weight_kg,
       FALSE, NULL::double precision,
       UPPER(f.category_name), f.exercise_name,
       LOWER(COALESCE(f.exercise_name, f.category_name, 'unknown')),
       (LOWER(COALESCE(f.category_name, '')) = 'warm_up'),
       f.hr_avg, f.hr_max, f.hr_min, f.hr_end,
       r.duration_sec, r.hr_recovery, f.volume_kg, f.est_1rm_kg, 'fit'::text
FROM strength_sets f
LEFT JOIN strength_sets r ON r.activity_id = f.activity_id AND r.set_index = f.set_index + 1 AND r.set_type = 'rest'
WHERE f.set_type = 'active'
  AND NOT EXISTS (SELECT 1 FROM strength_sets_exact x WHERE x.activity_id = f.activity_id)
"""

STRENGTH_EXACT_COLS = ["activity_id", "set_order", "start_time_utc", "category", "exercise_name", "reps",
                       "weight_kg", "is_bodyweight", "duration_sec", "probability", "source", "fetched_at"]

STRENGTH_SET_COLS = [
    "activity_id", "set_index", "set_type", "start_time", "duration_sec", "reps", "weight_kg",
    "category_code", "category_name", "subtype_code", "exercise_name", "candidate_categories",
    "hr_avg", "hr_max", "hr_min", "hr_end", "hr_recovery", "volume_kg", "est_1rm_kg",
]

STRENGTH_SUMMARY_COLS = ["activity_id", "category", "sub_category", "sets", "reps",
                         "max_weight_kg", "volume_kg", "duration_sec"]

# Meal logging from photos + daily check-in + single-row user profile.
# (The legacy ``nutrition_log`` table is untouched.)  No semicolons inside literals:
# the bootstrap splits on ";".
NUTRITION_SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS user_profile (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    height_cm DOUBLE PRECISION,
    age INTEGER,
    sex TEXT,
    start_weight_kg DOUBLE PRECISION,
    start_date DATE,
    goal_weight_kg DOUBLE PRECISION,
    goal_date DATE,
    protein_target_g DOUBLE PRECISION,
    kcal_target DOUBLE PRECISION,
    notes TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS meals (
    id BIGSERIAL PRIMARY KEY,
    eaten_at TIMESTAMPTZ NOT NULL,
    meal_type TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'estimated', 'confirmed', 'failed')),
    caption TEXT,
    clarifying_question TEXT,
    answer TEXT,
    model TEXT,
    raw_json JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    analyzed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_meals_eaten_at ON meals(eaten_at DESC);

CREATE INDEX IF NOT EXISTS idx_meals_status ON meals(status);

CREATE TABLE IF NOT EXISTS meal_photos (
    id BIGSERIAL PRIMARY KEY,
    meal_id BIGINT NOT NULL REFERENCES meals(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    taken_at TIMESTAMPTZ,
    width INTEGER,
    height INTEGER,
    caption TEXT
);

ALTER TABLE meal_photos ADD COLUMN IF NOT EXISTS caption TEXT;

CREATE INDEX IF NOT EXISTS idx_meal_photos_meal ON meal_photos(meal_id);

CREATE TABLE IF NOT EXISTS meal_items (
    id BIGSERIAL PRIMARY KEY,
    meal_id BIGINT NOT NULL REFERENCES meals(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    grams DOUBLE PRECISION,
    kcal DOUBLE PRECISION,
    protein_g DOUBLE PRECISION,
    carbs_g DOUBLE PRECISION,
    fat_g DOUBLE PRECISION,
    fiber_g DOUBLE PRECISION,
    water_ml DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    source TEXT NOT NULL DEFAULT 'estimate'
        CHECK (source IN ('estimate', 'label', 'recipe', 'weighed', 'user_edit')),
    locked BOOLEAN NOT NULL DEFAULT FALSE,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_meal_items_meal ON meal_items(meal_id);

CREATE TABLE IF NOT EXISTS meal_item_edits (
    id BIGSERIAL PRIMARY KEY,
    item_id BIGINT NOT NULL,
    meal_id BIGINT,
    field TEXT NOT NULL,
    old TEXT,
    new TEXT,
    at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_meal_item_edits_item ON meal_item_edits(item_id);

CREATE TABLE IF NOT EXISTS foods (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    portion TEXT,
    grams DOUBLE PRECISION,
    kcal DOUBLE PRECISION,
    protein_g DOUBLE PRECISION,
    carbs_g DOUBLE PRECISION,
    fat_g DOUBLE PRECISION,
    fiber_g DOUBLE PRECISION,
    water_ml DOUBLE PRECISION,
    parts JSONB,
    notes TEXT,
    uses INTEGER NOT NULL DEFAULT 0,
    last_used_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_foods_name ON foods (lower(name));

ALTER TABLE meals ADD COLUMN IF NOT EXISTS foods_reviewed_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS daily_checkin (
    date DATE PRIMARY KEY,
    sleep_hours DOUBLE PRECISION,
    sleep_quality SMALLINT CHECK (sleep_quality BETWEEN 1 AND 5),
    water_ml DOUBLE PRECISION,
    waist_cm DOUBLE PRECISION,
    neck_cm DOUBLE PRECISION,
    notes TEXT
)"""


ONBOARDING_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS body_photo_sessions (
    id BIGSERIAL PRIMARY KEY,
    session_date DATE NOT NULL UNIQUE,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS body_photos (
    id BIGSERIAL PRIMARY KEY,
    session_id BIGINT NOT NULL REFERENCES body_photo_sessions(id) ON DELETE CASCADE,
    pose TEXT NOT NULL CHECK (pose IN ('front', 'back', 'left', 'right', 'front_left_45',
                                       'front_right_45', 'flex_front', 'flex_back')),
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    taken_at TIMESTAMPTZ,
    width INTEGER,
    height INTEGER
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_body_photos_session_pose ON body_photos(session_id, pose);

CREATE TABLE IF NOT EXISTS body_measurements (
    date DATE PRIMARY KEY,
    waist_navel_cm DOUBLE PRECISION,
    neck_cm DOUBLE PRECISION,
    chest_cm DOUBLE PRECISION,
    hips_cm DOUBLE PRECISION,
    arm_relaxed_cm DOUBLE PRECISION,
    arm_flexed_cm DOUBLE PRECISION,
    thigh_cm DOUBLE PRECISION,
    calf_cm DOUBLE PRECISION,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS coach_intake (
    id SMALLINT PRIMARY KEY CHECK (id = 1),
    answers JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS fitness_tests (
    id BIGSERIAL PRIMARY KEY,
    date DATE NOT NULL,
    test_key TEXT NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    unit TEXT,
    reps INTEGER,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_fitness_tests_key ON fitness_tests(test_key, date DESC)
"""


BASE_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS daily_metrics (\n    "
    + ",\n    ".join(_DAILY_DEFS)
    + ",\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n)"
    + """;

CREATE TABLE IF NOT EXISTS activities (
    activity_id BIGINT PRIMARY KEY,
    date DATE,
    start_time_local TIMESTAMP,
    activity_name TEXT,
    activity_type TEXT,
    sport_type TEXT,
    duration_sec DOUBLE PRECISION,
    elapsed_duration_sec DOUBLE PRECISION,
    distance_m DOUBLE PRECISION,
    calories DOUBLE PRECISION,
    average_hr DOUBLE PRECISION,
    max_hr DOUBLE PRECISION,
    steps INTEGER,
    aerobic_training_effect DOUBLE PRECISION,
    anaerobic_training_effect DOUBLE PRECISION,
    training_effect_label VARCHAR(50),
    training_load DOUBLE PRECISION,
    moderate_intensity_min DOUBLE PRECISION,
    vigorous_intensity_min DOUBLE PRECISION,
    bb_difference DOUBLE PRECISION,
    total_sets INTEGER,
    total_reps INTEGER,
    elevation_gain_m DOUBLE PRECISION,
    average_speed DOUBLE PRECISION,
    avg_cadence DOUBLE PRECISION,
    avg_stride_length DOUBLE PRECISION,
    avg_respiration_rate DOUBLE PRECISION,
    vo2_max_value DOUBLE PRECISION,
    hr_zone_1_sec DOUBLE PRECISION,
    hr_zone_2_sec DOUBLE PRECISION,
    hr_zone_3_sec DOUBLE PRECISION,
    hr_zone_4_sec DOUBLE PRECISION,
    hr_zone_5_sec DOUBLE PRECISION,
    water_estimated_ml DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_activities_date ON activities(date DESC);

CREATE TABLE IF NOT EXISTS body_battery_events (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,
    event_type TEXT,
    start_time TIMESTAMP,
    duration_sec INTEGER,
    impact INTEGER,
    feedback TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_bb_events_date ON body_battery_events(date DESC);

""" + STRENGTH_SETS_SQL
    + ";\n\n" + STRENGTH_EXACT_SQL
    + ";\n\n" + NUTRITION_SCHEMA_SQL
)


# Columns added after the first release: CREATE TABLE IF NOT EXISTS does not add them to an
# existing table, so each one also gets an idempotent ALTER.
DAILY_ADDED_INT_COLS = ["kcal_total", "kcal_resting", "kcal_active"]


def ensure_daily_metrics_columns(cur) -> None:
    """Add later daily_metrics columns to an existing table (idempotent)."""
    for c in DAILY_ADDED_INT_COLS:
        cur.execute(f"ALTER TABLE daily_metrics ADD COLUMN IF NOT EXISTS {c} INTEGER")


def bootstrap_base_schema(cur) -> None:
    """Create daily_metrics / activities / body_battery_events (idempotent)."""
    for stmt in BASE_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)
    ensure_daily_metrics_columns(cur)


def ensure_nutrition_schema(cur) -> None:
    """Create the meal-logging tables if missing (idempotent)."""
    for stmt in NUTRITION_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)


def ensure_onboarding_schema(cur) -> None:
    """Create the "Start here" tables (body photos, measurements, intake, fitness tests); idempotent."""
    for stmt in ONBOARDING_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)


def ensure_strength_sets_table(cur) -> None:
    """Create ``strength_sets`` (+ index) if missing (idempotent)."""
    for stmt in STRENGTH_SETS_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)


def upsert_strength_sets(cur, sets, activity_id=None) -> int:
    """Upsert per-set rows (dicts from ``fit_activity.build_sets``) by (activity_id, set_index)."""
    import json

    n = 0
    update = ", ".join(f"{c} = EXCLUDED.{c}" for c in STRENGTH_SET_COLS[2:])
    sql = (
        f"INSERT INTO strength_sets ({','.join(STRENGTH_SET_COLS)}) "
        f"VALUES ({','.join('%s::jsonb' if c == 'candidate_categories' else '%s' for c in STRENGTH_SET_COLS)}) "
        f"ON CONFLICT (activity_id, set_index) DO UPDATE SET {update}, updated_at = NOW()"
    )
    for s in sets or []:
        aid = s.get("activity_id", activity_id)
        if aid is None or s.get("set_index") is None:
            continue
        vals = []
        for c in STRENGTH_SET_COLS:
            if c == "activity_id":
                vals.append(int(aid))
            elif c == "candidate_categories":
                vals.append(json.dumps(s.get("candidates") if s.get("candidates") is not None
                                       else s.get(c) or []))
            else:
                vals.append(s.get(c))
        cur.execute(sql, vals)
        n += 1
    return n


def upsert_strength_summary(cur, rows) -> int:
    """Upsert ``strength_exercise_summary`` rows (``strength_summary.normalize_summary`` output)."""
    cols = STRENGTH_SUMMARY_COLS
    upd = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols[3:])
    sql = (f"INSERT INTO strength_exercise_summary ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))}) "
           f"ON CONFLICT (activity_id, category, sub_category) DO UPDATE SET {upd}, updated_at = NOW()")
    n = 0
    for r in rows or []:
        if r.get("activity_id") is None or not r.get("category"):
            continue
        vals = [int(r["activity_id"]) if c == "activity_id" else r.get(c) for c in cols]
        if vals[2] is None:
            vals[2] = ""
        cur.execute(sql, vals)
        n += 1
    return n


def ensure_strength_exact_tables(cur) -> None:
    """Create ``strength_sets_exact`` + the ``strength_sets_effective`` view (idempotent)."""
    ensure_strength_sets_table(cur)
    for stmt in STRENGTH_EXACT_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)


def upsert_strength_exact(cur, rows) -> int:
    """Upsert exact-set rows (``exact_sets.build_rows`` output) by (activity_id, set_order); drops
    rows of the same activities beyond the new set count so re-loading a shorter list is exact."""
    cols = STRENGTH_EXACT_COLS
    upd = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols[2:])
    sql = (f"INSERT INTO strength_sets_exact ({','.join(cols)}) VALUES ({','.join(['%s'] * len(cols))}) "
           f"ON CONFLICT (activity_id, set_order) DO UPDATE SET {upd}")
    counts = {}
    n = 0
    for r in rows or []:
        if r.get("activity_id") is None or r.get("set_order") is None:
            continue
        cur.execute(sql, [r.get(c) for c in cols])
        counts[int(r["activity_id"])] = max(counts.get(int(r["activity_id"]), 0), int(r["set_order"]) + 1)
        n += 1
    for aid, cnt in counts.items():
        cur.execute("DELETE FROM strength_sets_exact WHERE activity_id = %s AND set_order >= %s", (aid, cnt))
    return n
