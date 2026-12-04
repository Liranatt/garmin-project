"""
Backfill ``strength_exercise_summary`` from the saved activity-list JSON (data/raw/activities/*.json).

If some strength activities in the DB still lack a summary, the activity list is re-fetched for
their date range (skip with --no-fetch).

Usage (from repo root):
    python scripts/backfill_strength_summary.py [--no-fetch]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import psycopg2  # noqa: E402

from base_schema import ensure_strength_sets_table, upsert_strength_summary  # noqa: E402
from db_utils import get_conn_str  # noqa: E402
from strength_summary import summary_rows_for_activities  # noqa: E402

log = logging.getLogger("backfill_strength_summary")
RAW_DIR = ROOT / "data" / "raw" / "activities"


def load_saved_activities() -> list:
    acts = {}
    for f in sorted(RAW_DIR.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            log.warning("skipping %s: %s", f.name, e)
            continue
        for a in data if isinstance(data, list) else []:
            if isinstance(a, dict) and a.get("activityId") is not None:
                acts[a["activityId"]] = a  # later files win
    return list(acts.values())


def refetch_activity_list(start, end) -> list:
    from garmin_personal_api import GarminPersonalAPI
    api = GarminPersonalAPI()
    api.authenticate()
    out, offset, page = [], 0, 100
    while True:
        res = api.get("/activitylist-service/activities/search/activities", start=offset, limit=page,
                      startDate=start.isoformat(), endDate=end.isoformat())
        if not isinstance(res, list) or not res:
            break
        out.extend(res)
        if len(res) < page:
            break
        offset += page
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / f"{start}_{end}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--no-fetch", action="store_true", help="never re-fetch the activity list")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    conn = psycopg2.connect(get_conn_str())
    conn.autocommit = True
    cur = conn.cursor()
    ensure_strength_sets_table(cur)
    log.info("upserted %d rows from saved JSON",
             upsert_strength_summary(cur, summary_rows_for_activities(load_saved_activities())))
    cur.execute("""SELECT a.activity_id, a.date FROM activities a
                   WHERE a.activity_type = 'strength_training'
                     AND NOT EXISTS (SELECT 1 FROM strength_exercise_summary s WHERE s.activity_id = a.activity_id)""")
    missing = cur.fetchall()
    if missing and not args.no_fetch:
        start, end = min(d for _, d in missing), max(d for _, d in missing)
        log.info("%d strength activities lack a summary; re-fetching %s..%s", len(missing), start, end)
        log.info("upserted %d rows after re-fetch",
                 upsert_strength_summary(cur, summary_rows_for_activities(refetch_activity_list(start, end))))
    elif missing:
        log.warning("%d strength activities have no summary", len(missing))
    cur.execute("SELECT count(*), count(distinct activity_id) FROM strength_exercise_summary")
    log.info("table now: rows, activities = %s", cur.fetchone())
    return 0


if __name__ == "__main__":
    sys.exit(main())
