"""Schema for post-workout debriefs.  Statements are split on the semicolon character, so keep
that character out of literals and comments."""
from __future__ import annotations

DEBRIEF_SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS workout_debriefs (
    id SERIAL PRIMARY KEY,
    activity_id BIGINT UNIQUE NOT NULL,
    activity_date DATE,
    activity_type TEXT,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'answered', 'skipped')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    answered_at TIMESTAMP,
    feeling SMALLINT CHECK (feeling BETWEEN 1 AND 5),
    rpe SMALLINT CHECK (rpe BETWEEN 1 AND 10),
    enjoyment SMALLINT CHECK (enjoyment BETWEEN 1 AND 5),
    pain_notes TEXT,
    notes TEXT,
    swim_strokes JSONB,
    breakdown JSONB,
    breakdown_version INTEGER,
    exact_sets_pending BOOLEAN NOT NULL DEFAULT FALSE,
    coach_note TEXT,
    coach_note_at TIMESTAMP,
    coach_note_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_workout_debriefs_status ON workout_debriefs(status, activity_date DESC)
"""


def ensure_debrief_schema(cur) -> None:
    """Create ``workout_debriefs`` if missing (idempotent)."""
    for stmt in DEBRIEF_SCHEMA_SQL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)
