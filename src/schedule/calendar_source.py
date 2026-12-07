"""Read the platform's calendar JSON (~/liranattar/state/calendar/upcoming.json) into ``calendar_events`` (never fetches the calendar itself).

CLI (morning cron job):  ``python -m src.schedule.calendar_source [--path P]``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from .availability import schedule_tz

DEFAULT_PATH = "/calendar/upcoming.json"


def source_path(path: Optional[str] = None) -> str:
    return path or os.getenv("CALENDAR_JSON") or DEFAULT_PATH


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=schedule_tz())


def _parse_event(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One JSON event -> row dict, or None when it has no usable start."""
    start_raw = raw.get("start")
    if not start_raw or not isinstance(start_raw, str):
        return None
    tz = schedule_tz()
    try:
        all_day = bool(raw.get("all_day")) or len(start_raw) == 10
        if all_day:
            sd = date.fromisoformat(start_raw[:10])
            start = datetime.combine(sd, datetime.min.time(), tzinfo=tz)
            end = None
            if raw.get("end"):
                end = datetime.combine(date.fromisoformat(str(raw["end"])[:10]), datetime.min.time(), tzinfo=tz)
        else:
            start = _aware(datetime.fromisoformat(start_raw))
            end = _aware(datetime.fromisoformat(raw["end"])) if raw.get("end") else None
    except (ValueError, TypeError):
        return None
    title = raw.get("title")
    uid = raw.get("uid") or hashlib.sha1(f"{title}|{start_raw}".encode("utf-8")).hexdigest()
    return {"uid": str(uid), "start_at": start, "end_at": end, "all_day": all_day, "title": title,
            "location": raw.get("location"), "description": raw.get("description"),
            "calendar": raw.get("calendar")}


def _read(path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """-> (data, status, error).  status is None when the file parsed fine."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None, "missing", f"calendar file not found: {path}"
    except (OSError, UnicodeDecodeError) as e:
        return None, "unreadable", f"calendar file unreadable: {e.__class__.__name__}"
    except ValueError:
        return None, "invalid", "calendar file is not valid JSON"
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        return None, "invalid", "calendar file has no 'events' list"
    return data, None, None


def _set_state(cur, *, pulled_at=None, source: str, n_events=None, error=None, keep_pulled=False) -> None:
    cur.execute(
        "INSERT INTO calendar_sync_state (id, pulled_at, refreshed_at, source_path, n_events, error) "
        "VALUES (1, %s, NOW(), %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
        "pulled_at = CASE WHEN %s THEN calendar_sync_state.pulled_at ELSE EXCLUDED.pulled_at END, "
        "refreshed_at = NOW(), source_path = EXCLUDED.source_path, "
        "n_events = CASE WHEN %s THEN calendar_sync_state.n_events ELSE EXCLUDED.n_events END, "
        "error = EXCLUDED.error",
        (pulled_at, source, n_events, error, keep_pulled, keep_pulled))


def refresh_calendar(cur, path: Optional[str] = None) -> Dict[str, Any]:
    """Upsert the file's events, drop cached events inside its coverage that vanished, keep older history."""
    p = source_path(path)
    data, status, error = _read(p)
    if status:
        _set_state(cur, source=p, error=error, keep_pulled=True)
        return {"ok": False, "status": status, "error": error, "n_events": 0, "upserted": 0, "deleted": 0,
                "skipped": 0, "pulled_at": None}

    pulled: Optional[datetime] = None
    try:
        pulled = _aware(datetime.fromisoformat(str(data.get("pulled"))))
    except (ValueError, TypeError):
        pass

    rows: List[Dict[str, Any]] = []
    skipped = 0
    for raw in data["events"]:
        row = _parse_event(raw) if isinstance(raw, dict) else None
        if row is None:
            skipped += 1
        else:
            rows.append(row)

    if pulled is not None:
        coverage_start = pulled - timedelta(days=1)
    elif rows:
        coverage_start = min(r["start_at"] for r in rows)
    else:
        coverage_start = None

    for r in rows:
        cur.execute(
            "INSERT INTO calendar_events (uid, start_at, end_at, all_day, title, location, description, calendar) "
            "VALUES (%(uid)s, %(start_at)s, %(end_at)s, %(all_day)s, %(title)s, %(location)s, %(description)s, "
            "%(calendar)s) ON CONFLICT (uid, start_at) DO UPDATE SET end_at = EXCLUDED.end_at, "
            "all_day = EXCLUDED.all_day, title = EXCLUDED.title, location = EXCLUDED.location, "
            "description = EXCLUDED.description, calendar = EXCLUDED.calendar, last_seen = NOW()", r)

    deleted = 0
    if coverage_start is not None:
        keep = {(r["uid"], r["start_at"].astimezone(timezone.utc)) for r in rows}
        cur.execute("SELECT uid, start_at FROM calendar_events WHERE start_at >= %s", (coverage_start,))
        for old in cur.fetchall():
            if (old["uid"], old["start_at"].astimezone(timezone.utc)) not in keep:
                cur.execute("DELETE FROM calendar_events WHERE uid = %s AND start_at = %s",
                            (old["uid"], old["start_at"]))
                deleted += 1

    _set_state(cur, pulled_at=pulled, source=p, n_events=len(rows), error=None)
    return {"ok": True, "status": "ok", "error": None, "n_events": len(rows), "upserted": len(rows),
            "deleted": deleted, "skipped": skipped, "pulled_at": pulled.isoformat() if pulled else None}


def get_state(cur) -> Dict[str, Any]:
    cur.execute("SELECT pulled_at, refreshed_at, source_path, n_events, error FROM calendar_sync_state WHERE id = 1")
    return cur.fetchone() or {"pulled_at": None, "refreshed_at": None, "source_path": None, "n_events": None,
                              "error": None}


def refresh_if_stale(cur, path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Cheap check for GET endpoints: re-read only when the file is newer than the last refresh
    (or the source path changed).  Returns the refresh result, or None when nothing was done."""
    p = source_path(path)
    state = get_state(cur)
    try:
        mtime = datetime.fromtimestamp(os.stat(p).st_mtime, tz=timezone.utc)
    except OSError:
        if state["error"] and state["source_path"] == p:
            return None  # missing file already recorded
        return refresh_calendar(cur, p)
    # the file exists now but the last attempt found none: read it even if its mtime is older than
    # that attempt (e.g. a database restored from a machine without the file)
    was_missing = (state["error"] or "").startswith("calendar file not found")
    if (state["refreshed_at"] is None or state["source_path"] != p or mtime > state["refreshed_at"]
            or was_missing):
        return refresh_calendar(cur, p)
    return None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Refresh the cached calendar from the platform calendar JSON")
    ap.add_argument("--path", default=None, help="JSON file (default: $CALENDAR_JSON)")
    args = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv()
    from ..nutrition import db
    from .schema import ensure_schedule_schema

    with db.cursor() as cur:
        ensure_schedule_schema(cur)
        res = refresh_calendar(cur, args.path)
    if res["ok"]:
        print(f"calendar refreshed: {res['n_events']} events, {res['deleted']} removed, "
              f"{res['skipped']} skipped, pulled {res['pulled_at']}")
        return 0
    print(f"calendar NOT refreshed ({res['status']}): {res['error']}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
