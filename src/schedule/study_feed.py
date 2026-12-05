"""Classes, exams and deadlines from the study pipeline's own iCal feed.

The study pipeline (``calendar_feed.py``) writes one ``.ics`` file into a folder on the server: the weekly
timetable with rooms (weekly RRULE until the semester ends), exams, Moodle deadlines, the academic calendar and
lecture changes announced in staff mail. The file name is a secret, so this module reads every ``*.ics`` in
``STUDY_FEED_DIR`` (default ``/study-feed``, mounted read-only) and never needs the name.

Parsed calendars are cached by (file, mtime); occurrences are expanded per request. Each occurrence has
``source = "study"``, a ``category`` (class, exam, deadline, calendar, event) and ``blocks``: deadlines (the feed
gives them a 15-minute placeholder length) and all-day entries are shown but never block training time.
"""
from __future__ import annotations

import os
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

DEFAULT_DIR = "/study-feed"
POINT_MAX_MIN = 15
EXAM_WORDS = ("מבחן", "בוחן", "exam", "quiz", "מועד")

_lock = threading.Lock()
_cache: Dict[str, Any] = {"key": None, "cals": [], "error": None}


def feed_dir() -> Path:
    return Path(os.getenv("STUDY_FEED_DIR") or DEFAULT_DIR)


def _files(d: Path) -> List[Path]:
    try:
        return sorted(p for p in d.glob("*.ics") if p.is_file())
    except OSError:
        return []


def _load(d: Path) -> Tuple[list, Optional[str], List[Path]]:
    files = _files(d)
    key = tuple((str(p), p.stat().st_mtime) for p in files)
    with _lock:
        if _cache["key"] == key:
            return _cache["cals"], _cache["error"], files
        cals, error = [], None
        if not files:
            error = f"no study calendar feed (*.ics) in {d}"
        else:
            try:
                import icalendar
                for p in files:
                    cals.append(icalendar.Calendar.from_ical(p.read_bytes()))
            except Exception as exc:  # unreadable or invalid file: report, never crash the schedule
                cals, error = [], f"study calendar feed unreadable: {type(exc).__name__}"
        _cache.update(key=key, cals=cals, error=error)
        return cals, error, files


def _category(title: str, all_day: bool, minutes: Optional[int], recurring: bool) -> str:
    t = (title or "").casefold()
    if all_day:
        return "calendar"
    # a point in time (Moodle due date, a quiz's closing time) is a deadline even when it says "בוחן":
    # real exams have a length
    if minutes is not None and minutes <= POINT_MAX_MIN:
        return "deadline"
    if any(w in t for w in EXAM_WORDS):
        return "exam"
    if recurring:
        return "class"
    return "event"


def _as_local(v, tz: ZoneInfo):
    if isinstance(v, datetime):
        return v.astimezone(tz) if v.tzinfo else v.replace(tzinfo=tz)
    return v  # a date (all-day)


def events_between(first: date, last: date, tz: ZoneInfo, d: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Occurrences touching the local days ``first``..``last`` (inclusive). Empty when there is no feed."""
    cals, _err, _files_ = _load(d or feed_dir())
    if not cals:
        return []
    import recurring_ical_events

    lo = datetime.combine(first, time(0, 0), tzinfo=tz)
    hi = datetime.combine(last + timedelta(days=1), time(0, 0), tzinfo=tz)
    out, seen = [], set()
    for cal in cals:
        # expanded occurrences lose their RRULE, so note which events repeat (the weekly timetable)
        recurring = {str(c.get("UID") or "") for c in cal.walk("VEVENT") if c.get("RRULE") is not None}
        for ev in recurring_ical_events.of(cal).between(lo, hi):
            s = _as_local(ev.get("DTSTART").dt, tz)
            e_prop = ev.get("DTEND")
            e = _as_local(e_prop.dt, tz) if e_prop is not None else None
            all_day = not isinstance(s, datetime)
            uid = str(ev.get("UID") or "")
            key = (uid, s.isoformat())
            if key in seen:
                continue
            seen.add(key)
            minutes = int((e - s).total_seconds() // 60) if (not all_day and e is not None) else None
            title = str(ev.get("SUMMARY") or "")
            cat = _category(title, all_day, minutes, uid in recurring)
            out.append({"source": "study", "uid": uid, "title": title, "location": str(ev.get("LOCATION") or ""),
                        "start": s, "end": e, "all_day": all_day, "category": cat,
                        "blocks": not all_day and cat != "deadline"})
    out.sort(key=lambda o: (o["start"] if isinstance(o["start"], datetime)
                            else datetime.combine(o["start"], time(0, 0), tzinfo=tz), o["title"]))
    return out


def status(d: Optional[Path] = None) -> Dict[str, Any]:
    d = d or feed_dir()
    cals, err, files = _load(d)
    mtime = max((p.stat().st_mtime for p in files), default=None)
    return {"found": bool(cals), "files": len(files), "error": err,
            "updated_at": datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="minutes") if mtime else None}
