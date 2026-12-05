"""Schedule tables: cached calendar events, places, calendar sync state (idempotent).

Statements are split on semicolons, so keep semicolons out of literals and comments.
"""
SCHEDULE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS calendar_events (
    uid TEXT NOT NULL,
    start_at TIMESTAMPTZ NOT NULL,
    end_at TIMESTAMPTZ,
    all_day BOOLEAN NOT NULL DEFAULT FALSE,
    title TEXT,
    location TEXT,
    description TEXT,
    calendar TEXT,
    first_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (uid, start_at)
);

CREATE INDEX IF NOT EXISTS idx_calendar_events_start ON calendar_events (start_at);

CREATE TABLE IF NOT EXISTS places (
    id SERIAL PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    match_terms TEXT[] NOT NULL DEFAULT '{}',
    locations TEXT[] NOT NULL DEFAULT '{}',
    travel_min INTEGER NOT NULL DEFAULT 0,
    is_home BOOLEAN NOT NULL DEFAULT FALSE,
    notes TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS calendar_sync_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    pulled_at TIMESTAMPTZ,
    refreshed_at TIMESTAMPTZ,
    source_path TEXT,
    n_events INTEGER,
    error TEXT
);

CREATE TABLE IF NOT EXISTS schedule_events (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    start_at TIMESTAMPTZ NOT NULL,
    end_at TIMESTAMPTZ NOT NULL,
    all_day BOOLEAN NOT NULL DEFAULT FALSE,
    kind TEXT NOT NULL DEFAULT 'personal',
    place TEXT,
    notes TEXT,
    repeat_weekly_until DATE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_schedule_events_start ON schedule_events (start_at)
"""


def ensure_schedule_schema(cur) -> None:
    """Create the schedule tables if missing (idempotent)."""
    for stmt in SCHEDULE_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)
