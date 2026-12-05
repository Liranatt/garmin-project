"""The owner's own calendar entries, typed into the site (work hours, plans, anything not in another calendar).

Rows live in ``schedule_events``. An entry can repeat every week until ``repeat_weekly_until`` (inclusive): the
occurrences keep the same wall-clock time in the schedule time zone, also across a DST change. Occurrences are
returned in the same shape as the other calendar sources, with ``source = "mine"`` and the row ``id``.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any, Dict, List, Sequence
from zoneinfo import ZoneInfo

KINDS = ["work", "study", "personal", "social", "training", "other"]
MAX_REPEAT_DAYS = 366


def _local(dt: datetime, tz: ZoneInfo) -> datetime:
    return dt.astimezone(tz) if dt.tzinfo else dt.replace(tzinfo=tz)


def occurrence(row: Dict[str, Any], start: datetime, end: datetime) -> Dict[str, Any]:
    return {
        "source": "mine", "id": row["id"], "kind": row.get("kind") or "personal",
        "title": row["title"], "location": row.get("place") or "", "notes": row.get("notes"),
        "start": start, "end": end, "all_day": bool(row.get("all_day")),
        "repeat_weekly_until": (row["repeat_weekly_until"].isoformat()
                                if row.get("repeat_weekly_until") else None),
    }


def expand(rows: Sequence[Dict[str, Any]], first: date, last: date, tz: ZoneInfo) -> List[Dict[str, Any]]:
    """Occurrences touching the local days ``first``..``last`` (inclusive)."""
    lo = datetime.combine(first, time(0, 0), tzinfo=tz)
    hi = datetime.combine(last + timedelta(days=1), time(0, 0), tzinfo=tz)
    out: List[Dict[str, Any]] = []
    for r in rows:
        s0, e0 = _local(r["start_at"], tz), _local(r["end_at"], tz)
        length = e0 - s0
        until = r.get("repeat_weekly_until")
        n = 0
        while True:
            d = s0.date() + timedelta(days=7 * n)
            if n and (until is None or d > until):
                break
            s = datetime.combine(d, s0.timetz().replace(tzinfo=None), tzinfo=tz)  # same wall-clock time
            e = s + length
            if s >= hi:
                break
            if e > lo:
                out.append(occurrence(r, s, e))
            n += 1
            if n > MAX_REPEAT_DAYS // 7 + 1:
                break
    out.sort(key=lambda o: (o["start"], o["id"]))
    return out


def load(cur, first: date, last: date, tz: ZoneInfo) -> List[Dict[str, Any]]:
    lo = datetime.combine(first, time(0, 0), tzinfo=tz)
    hi = datetime.combine(last + timedelta(days=1), time(0, 0), tzinfo=tz)
    cur.execute("SELECT * FROM schedule_events WHERE start_at < %s "
                "AND (end_at > %s OR repeat_weekly_until >= %s) ORDER BY start_at, id", (hi, lo, first))
    return expand(list(cur.fetchall()), first, last, tz)


def row_json(r: Dict[str, Any], tz: ZoneInfo) -> Dict[str, Any]:
    return {"id": r["id"], "title": r["title"], "kind": r["kind"], "place": r["place"], "notes": r["notes"],
            "all_day": r["all_day"],
            "start": _local(r["start_at"], tz).isoformat(timespec="minutes"),
            "end": _local(r["end_at"], tz).isoformat(timespec="minutes"),
            "repeat_weekly_until": r["repeat_weekly_until"].isoformat() if r["repeat_weekly_until"] else None}
