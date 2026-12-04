"""
Base schema bootstrap
=====================
Idempotent ``CREATE TABLE IF NOT EXISTS`` for the two core tables the whole
project reads/writes: ``daily_metrics`` and ``activities`` (plus the
``body_battery_events`` table referenced by the agents).  Supplementary tables
live in ``enhanced_schema.py`` / ``correlation_engine.py``.

``daily_metrics`` columns mirror ``enhanced_fetcher.DAILY_COLS`` plus the
columns added by the bulk-merge (``garmin_merge.py``).  ``activities`` uses the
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
}

# Columns added later by garmin_merge.py (kept here so a fresh DB has them too).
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

CREATE INDEX IF NOT EXISTS idx_bb_events_date ON body_battery_events(date DESC)
"""
)


def bootstrap_base_schema(cur) -> None:
    """Create daily_metrics / activities / body_battery_events (idempotent)."""
    for stmt in BASE_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)
