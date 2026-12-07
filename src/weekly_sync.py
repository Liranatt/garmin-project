"""
Garmin Weekly Sync - CLI entrypoint.

Run from src/:
    python weekly_sync.py            # Full pipeline
    python weekly_sync.py --fetch    # Fetch only
    python weekly_sync.py --analyze  # Analyze only (skip fetch)
    python weekly_sync.py --fetch --local --start 2026-01-01 --end 2026-12-04
        # Fetch into data/ (CSV + raw JSON) without a database
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date

from dotenv import load_dotenv

from pipeline.weekly_pipeline import WeeklySyncPipeline

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("weekly_sync")


def main() -> None:
    parser = argparse.ArgumentParser(description="Garmin Weekly Sync Pipeline")
    parser.add_argument("--fetch", action="store_true", help="Fetch run (the nightly sync uses it)")
    parser.add_argument("--analyze", action="store_true", help="Analyze only - skip Garmin fetch")
    parser.add_argument("--days", type=int, default=7, help="Days to fetch (default: 7)")
    parser.add_argument("--start", type=date.fromisoformat, help="Fetch start date YYYY-MM-DD (overrides --days)")
    parser.add_argument("--end", type=date.fromisoformat, help="Fetch end date YYYY-MM-DD (default: today)")
    parser.add_argument("--local", action="store_true",
                        help="Store to data/ (CSV + raw JSON) instead of PostgreSQL; skips DB-only steps")
    args = parser.parse_args()

    pipeline = WeeklySyncPipeline(fetch_days=args.days, start=args.start, end=args.end, local=args.local)
    success = pipeline.run(skip_fetch=args.analyze, skip_ai=args.fetch)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
