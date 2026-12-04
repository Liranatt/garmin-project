"""Upsert data/daily_metrics.csv and data/activities.csv into the configured PostgreSQL DB.

Idempotent: re-running updates existing rows (by date / activity_id).  Creates the
schema first (same bootstrap as pipeline startup).

    python scripts/import_local_csv.py [--data-dir data]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from db_utils import connect, get_conn_str  # noqa: E402
from enhanced_fetcher import ACTIVITY_COLS, DAILY_COLS, EnhancedGarminDataFetcher  # noqa: E402
from base_schema import _INT, _TEXT, _TIMESTAMP  # noqa: E402

log = logging.getLogger("import_local_csv")


def _daily_rows(path: Path) -> dict:
    df = pd.read_csv(path)
    rows = {}
    for rec in df.to_dict("records"):
        row = {}
        for c in DAILY_COLS:
            v = rec.get(c)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                continue
            if c not in _TEXT and c not in _TIMESTAMP and c != "date":
                v = float(v)
                if c in _INT:
                    v = int(round(v))
            row[c] = v
        row["date"] = str(row["date"])[:10]
        rows[row["date"]] = row
    return rows


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    if not get_conn_str():
        log.error("POSTGRES_CONNECTION_STRING / DATABASE_URL is not set")
        return 1

    from enhanced_schema import upgrade_database
    upgrade_database(get_conn_str())

    fetcher = EnhancedGarminDataFetcher(local=False)
    with connect() as conn:
        conn.autocommit = False
        with conn.cursor() as cur:
            dpath = args.data_dir / "daily_metrics.csv"
            if dpath.exists():
                n = fetcher._upsert_daily_metrics(cur, _daily_rows(dpath))
                log.info("daily_metrics: upserted %d rows from %s", n, dpath)
            apath = args.data_dir / "activities.csv"
            if apath.exists():
                adf = pd.read_csv(apath).reindex(columns=ACTIVITY_COLS)
                n = fetcher._upsert_activities(cur, adf)
                log.info("activities: upserted %d rows from %s", n, apath)
            cur.execute("SELECT (SELECT COUNT(*) FROM daily_metrics), (SELECT COUNT(*) FROM activities)")
            dm, ac = cur.fetchone()
        conn.commit()
    log.info("DB now has %d daily_metrics rows and %d activities rows", dm, ac)
    return 0


if __name__ == "__main__":
    sys.exit(main())
