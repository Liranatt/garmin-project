"""
Load exact (post-edit) strength sets from a Garmin Connect export text file into
``strength_sets_exact`` (idempotent upsert; see ``src/exact_sets.py`` for the format).

The file only has UTC time-of-day per set, so each activity's date is taken from the first FIT set
time in ``strength_sets`` (nearest-day match), else from ``activities.date``.

Usage (from repo root):
    python scripts/load_exact_sets.py data/raw/exercise_sets/2026-12-04_all.txt [--dry-run]
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import psycopg2  # noqa: E402

from base_schema import ensure_strength_exact_tables, upsert_strength_exact  # noqa: E402
from db_utils import get_conn_str  # noqa: E402
from exact_sets import build_rows, parse_text  # noqa: E402

log = logging.getLogger("load_exact_sets")


def activity_refs(cur, ids) -> dict:
    """activity_id -> reference UTC datetime (first FIT set) or date (activities.date)."""
    ids = list(ids)
    refs = {}
    cur.execute("SELECT activity_id, MIN(start_time) FROM strength_sets "
                "WHERE activity_id = ANY(%s) AND start_time IS NOT NULL GROUP BY activity_id", (ids,))
    refs.update({a: t for a, t in cur.fetchall()})
    cur.execute("SELECT activity_id, date FROM activities WHERE activity_id = ANY(%s)", (ids,))
    for a, d in cur.fetchall():
        if a not in refs and d is not None:
            refs[a] = d
    return refs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("file", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="parse and report, write nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parsed = parse_text(args.file.read_text(encoding="utf-8"))
    conn = psycopg2.connect(get_conn_str())
    conn.autocommit = True
    cur = conn.cursor()
    refs = activity_refs(cur, parsed.activities)
    missing = [a for a in parsed.activities if a not in refs]
    if missing:
        log.warning("no reference date for %d activities (times left NULL): %s", len(missing), missing[:5])
    rows = build_rows(parsed, refs, datetime.now(timezone.utc).replace(tzinfo=None))
    unknown = {r["activity_id"] for r in rows if r["category"] is None}
    if unknown:
        log.warning("sets with unknown exercise index in %d activities", len(unknown))
    log.info("parsed %d activities, %d sets (%d without time)", len(parsed.activities), len(rows),
             sum(1 for r in rows if r["start_time_utc"] is None))
    if args.dry_run:
        return 0
    ensure_strength_exact_tables(cur)
    log.info("upserted %d rows", upsert_strength_exact(cur, rows))
    cur.execute("SELECT count(*), count(distinct activity_id) FROM strength_sets_exact")
    log.info("table now: rows, activities = %s", cur.fetchone())
    return 0


if __name__ == "__main__":
    sys.exit(main())
