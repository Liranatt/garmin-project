"""
Backfill FIT files (and per-set strength data) for activities already in the DB.

* downloads ``data/raw/fit/<activity_id>.fit`` for every activity (skips files present);
* parses sets for ``strength_training`` activities and upserts ``strength_sets``;
* idempotent, throttled (~0.5 s between API calls), backs off on 429/5xx.

Usage (from repo root):
    python scripts/backfill_fit.py [--limit N] [--no-download] [--types strength_training,running]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import psycopg2  # noqa: E402

from base_schema import ensure_strength_sets_table, upsert_strength_sets  # noqa: E402
from db_utils import get_conn_str  # noqa: E402
from fit_activity import DEFAULT_FIT_DIR, download_fit, fit_path, parse_fit_sets  # noqa: E402
from garmin_personal_api import GarminAPIError, GarminAuthError, GarminNotAvailable, GarminPersonalAPI  # noqa: E402

log = logging.getLogger("backfill_fit")
STRENGTH = "strength_training"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--limit", type=int, default=None, help="max activities to process")
    ap.add_argument("--throttle", type=float, default=0.5)
    ap.add_argument("--types", default=None, help="comma list of activity_type values (default: all)")
    ap.add_argument("--no-download", action="store_true", help="only parse FIT files already on disk")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    conn = psycopg2.connect(get_conn_str())
    conn.autocommit = True
    cur = conn.cursor()
    ensure_strength_sets_table(cur)

    sql = "SELECT activity_id, activity_type, date FROM activities"
    params: tuple = ()
    if args.types:
        sql += " WHERE activity_type = ANY(%s)"
        params = (args.types.split(","),)
    cur.execute(sql + " ORDER BY date DESC, activity_id DESC", params)
    acts = cur.fetchall()
    if args.limit:
        acts = acts[: args.limit]
    log.info("%d activities to process", len(acts))

    api = None if args.no_download else GarminPersonalAPI(throttle=args.throttle)
    stats = {"downloaded": 0, "cached": 0, "failed": 0, "unavailable": 0,
             "strength_with_sets": 0, "strength_no_sets": 0, "sets": 0}
    failures = []
    for i, (aid, atype, d) in enumerate(acts, 1):
        path = fit_path(aid)
        try:
            if path.exists() and path.stat().st_size > 0:
                stats["cached"] += 1
            elif api is None:
                continue
            else:
                for attempt in range(4):  # extra backoff on top of the client's own retries
                    try:
                        download_fit(api, aid)
                        stats["downloaded"] += 1
                        break
                    except GarminAPIError as e:
                        if isinstance(e, (GarminAuthError, GarminNotAvailable)) or attempt == 3:
                            raise
                        wait = 30 * (attempt + 1)
                        log.warning("activity %s: %s; sleeping %ds", aid, e, wait)
                        time.sleep(wait)
            if atype == STRENGTH:
                rows = parse_fit_sets(fit_path(aid))
                n = upsert_strength_sets(cur, [dict(r, activity_id=aid) for r in rows])
                stats["sets"] += n
                stats["strength_with_sets" if n else "strength_no_sets"] += 1
        except GarminNotAvailable:
            stats["unavailable"] += 1
            failures.append((aid, atype, "404"))
        except GarminAuthError:
            log.error("Auth failed; aborting.")
            return 2
        except Exception as e:  # keep going: one bad activity must not stop the backfill
            stats["failed"] += 1
            failures.append((aid, atype, type(e).__name__))
            log.warning("activity %s (%s) failed: %s", aid, atype, e)
        if i % 25 == 0 or i == len(acts):
            log.info("progress %d/%d  %s", i, len(acts), stats)
    log.info("done: %s", stats)
    if failures:
        log.info("failures (id, type, reason): %s", failures)
    cur.close()
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
