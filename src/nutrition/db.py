"""Tiny DB helper for the nutrition package (per-call connection, autocommit on success).

``NUTRITION_DB_SCHEMA`` (tests only) pins ``search_path`` to an isolated schema.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

from psycopg2.extras import RealDictCursor

from .. import db_utils


def connect():
    """Session TimeZone follows ``MEAL_TZ`` (when set) so "day" boundaries match the app's zone."""
    opts = []
    schema = os.getenv("NUTRITION_DB_SCHEMA")
    if schema:
        opts.append(f"-c search_path={schema},public")
    tz = os.getenv("MEAL_TZ")
    if tz and tz.replace("/", "").replace("_", "").replace("-", "").replace("+", "").isalnum():
        opts.append(f"-c timezone={tz}")
    return db_utils.connect(options=" ".join(opts)) if opts else db_utils.connect()


@contextmanager
def cursor():
    conn = connect()
    try:
        cur = conn.cursor(cursor_factory=RealDictCursor)
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
