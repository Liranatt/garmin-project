"""Analyze all pending meals (cron ~22:30).  Usage: python scripts/analyze_meals.py"""
from __future__ import annotations

import json
import logging
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))
if not os.getenv("POSTGRES_CONNECTION_STRING") and os.getenv("DATABASE_URL"):
    os.environ["POSTGRES_CONNECTION_STRING"] = os.environ["DATABASE_URL"]

from src.base_schema import ensure_nutrition_schema  # noqa: E402
from src.nutrition import db  # noqa: E402
from src.nutrition.runner import analyze_pending  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with db.cursor() as cur:
        ensure_nutrition_schema(cur)
    res = analyze_pending()
    print(json.dumps(res))
    return 1 if res.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
