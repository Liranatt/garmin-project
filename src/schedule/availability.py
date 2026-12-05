"""Pure free-slot computation (no DB): events + places -> free training slots per day.

Datetimes are timezone-aware.  All arithmetic is done on UTC instants so DST-change days are exact.
An event without an end time blocks nothing (treated as a point in time).
"""
from __future__ import annotations

import os
import unicodedata
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

LOCATIONS = ["building_gym", "home_bodyweight", "big_gym", "pool", "building_pilates", "outdoor_run"]

DEFAULT_TZ = "Asia/Jerusalem"
DEFAULT_WINDOW = "07:00-20:00"
DEFAULT_MIN_SLOT = 25
MAX_SESSION_MIN = 60
# event fields copied untouched into the day payload (which calendar it came from, editable id, ...)
PASS_THROUGH = ("source", "id", "kind", "category", "notes", "repeat_weekly_until", "blocks", "uid")
FULL_FROM_MIN = 45

Place = Dict[str, Any]
Event = Dict[str, Any]


# ---- config ----------------------------------------------------------------------------------

def schedule_tz() -> ZoneInfo:
    try:
        return ZoneInfo(os.getenv("SCHEDULE_TZ") or DEFAULT_TZ)
    except Exception:
        return ZoneInfo(DEFAULT_TZ)


def parse_window(raw: Optional[str]) -> Tuple[time, time]:
    """'07:00-20:00' -> (time, time); invalid or empty input falls back to the default window."""
    for candidate in (raw, DEFAULT_WINDOW):
        try:
            a, b = (candidate or "").split("-")
            ta, tb = time.fromisoformat(a.strip()), time.fromisoformat(b.strip())
            if ta < tb:
                return ta, tb
        except (ValueError, AttributeError):
            continue
    return time(7, 0), time(20, 0)


def training_window() -> Tuple[time, time]:
    return parse_window(os.getenv("TRAINING_WINDOW"))


def min_slot_min() -> int:
    try:
        v = int(os.getenv("MIN_SLOT_MIN", ""))
        return v if v > 0 else DEFAULT_MIN_SLOT
    except ValueError:
        return DEFAULT_MIN_SLOT


# ---- matching --------------------------------------------------------------------------------

def _norm(s: Optional[str]) -> str:
    return unicodedata.normalize("NFC", s or "").casefold()


def match_place(title: Optional[str], location: Optional[str], places: Sequence[Place]) -> Optional[Place]:
    """First place (in list order) with a match term that is a substring of the title or the location."""
    hay = [_norm(title), _norm(location)]
    for p in places:
        for term in p.get("match_terms") or []:
            t = _norm(term).strip()
            if t and any(t in h for h in hay):
                return p
    return None


def base_place(all_day_events: Sequence[Event], places: Sequence[Place]) -> Optional[Place]:
    """First all-day event matching a place, else the home place, else None."""
    for ev in all_day_events:
        p = match_place(ev.get("title"), ev.get("location"), places)
        if p:
            return p
    for p in places:
        if p.get("is_home"):
            return p
    return None


def travel(a: Optional[Place], b: Optional[Place]) -> int:
    """Minutes to get between two places: max of their travel_min, 0 if same or unknown."""
    if a is None or b is None or a.get("name") == b.get("name"):
        return 0
    return max(int(a.get("travel_min") or 0), int(b.get("travel_min") or 0))


# ---- helpers ---------------------------------------------------------------------------------

def _utc(dt: datetime, tz: ZoneInfo) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return dt.astimezone(timezone.utc)


def _minutes(a: datetime, b: datetime) -> int:
    return int((b - a).total_seconds() // 60)


def _local_dt(day: date, t: time, tz: ZoneInfo) -> datetime:
    return datetime.combine(day, t, tzinfo=tz).astimezone(timezone.utc)


def _iso(dt: datetime, tz: ZoneInfo) -> str:
    return dt.astimezone(tz).isoformat(timespec="minutes")


def merge_intervals(iv: List[Tuple[datetime, datetime]]) -> List[Tuple[datetime, datetime]]:
    out: List[Tuple[datetime, datetime]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def _all_day_covers(ev: Event, day: date, tz: ZoneInfo) -> bool:
    s = ev["start"]
    sd = s.astimezone(tz).date() if isinstance(s, datetime) else s
    e = ev.get("end")
    if e is None:
        ed = sd + timedelta(days=1)
    else:
        ed = e.astimezone(tz).date() if isinstance(e, datetime) else e
        if ed <= sd:
            ed = sd + timedelta(days=1)
    return sd <= day < ed


def _sort_key(v, tz: ZoneInfo) -> datetime:
    if isinstance(v, datetime):
        return _utc(v, tz)
    return datetime.combine(v, time(0, 0), tzinfo=tz).astimezone(timezone.utc)


def option_kind(usable_min: int) -> str:
    return "focused" if usable_min < FULL_FROM_MIN else "full"


# ---- main ------------------------------------------------------------------------------------

def compute_day(day: date, events: Sequence[Event], places: Sequence[Place], *, tz: Optional[ZoneInfo] = None,
                window: Optional[Tuple[time, time]] = None, min_slot: Optional[int] = None,
                max_session: int = MAX_SESSION_MIN) -> Dict[str, Any]:
    """Day payload: {date, base_place, events, slots, totals}.

    ``events``: dicts with ``start``/``end`` (aware datetimes, or dates for all-day), ``all_day``,
    ``title``, ``location``.  ``places``: dicts with ``name``, ``match_terms``, ``locations``,
    ``travel_min``, ``is_home``.
    """
    tz = tz or schedule_tz()
    wa, wb = window or training_window()
    min_slot = min_slot or min_slot_min()
    w0, w1 = _local_dt(day, wa, tz), _local_dt(day, wb, tz)

    all_day = sorted((e for e in events if e.get("all_day") and _all_day_covers(e, day, tz)),
                     key=lambda e: (_sort_key(e["start"], tz), e.get("title") or ""))
    base = base_place(all_day, places)

    # timed events intersecting the window (with a positive duration to block)
    timed = []
    for e in events:
        if e.get("all_day") or e.get("end") is None or e.get("blocks") is False:
            continue
        s, en = _utc(e["start"], tz), _utc(e["end"], tz)
        if en <= s or en <= w0 or s >= w1:
            continue
        timed.append({"ev": e, "s": s, "e": en, "place": match_place(e.get("title"), e.get("location"), places)})

    merged = merge_intervals([(max(t["s"], w0), min(t["e"], w1)) for t in timed])
    busy = sum(_minutes(s, e) for s, e in merged)

    # gaps inside the window
    gaps: List[Tuple[datetime, datetime]] = []
    cur = w0
    for s, e in merged:
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < w1:
        gaps.append((cur, w1))

    slots = []
    for g0, g1 in gaps:
        minutes = _minutes(g0, g1)
        if minutes < min_slot:
            continue
        prev = [t for t in timed if t["e"] <= g0]
        if g0 == w0 or not prev:
            from_place = base
        else:
            last_end = max(t["e"] for t in prev)
            cands = [t["place"] for t in prev if t["e"] == last_end and t["place"]]
            from_place = cands[0] if cands else base
        nxt = [t for t in timed if t["s"] >= g1]
        if g1 == w1 or not nxt:
            to_place = base
        else:
            first_start = min(t["s"] for t in nxt)
            cands = [t["place"] for t in nxt if t["s"] == first_start and t["place"]]
            to_place = cands[0] if cands else base

        options, seen = [], set()
        for p in (from_place, to_place):
            if p is None or p["name"] in seen:
                continue
            seen.add(p["name"])
            usable = minutes - travel(from_place, p) - travel(p, to_place)
            if usable >= min_slot:
                options.append({"place": p["name"], "locations": list(p.get("locations") or []),
                                "usable_min": usable, "max_session_min": min(usable, max_session),
                                "kind": option_kind(usable)})
        slots.append({"start": _iso(g0, tz), "end": _iso(g1, tz), "minutes": minutes,
                      "from_place": from_place["name"] if from_place else None,
                      "to_place": to_place["name"] if to_place else None, "options": options})

    ev_out = []
    for e in sorted(events, key=lambda x: (not x.get("all_day"), _sort_key(x["start"], tz))):
        extra = {k: e[k] for k in PASS_THROUGH if k in e}
        if e.get("all_day"):
            if not _all_day_covers(e, day, tz):
                continue
            s = e["start"]
            en = e.get("end")
            ev_out.append({"start": (s.astimezone(tz).date() if isinstance(s, datetime) else s).isoformat(),
                           "end": (None if en is None else
                                   (en.astimezone(tz).date() if isinstance(en, datetime) else en).isoformat()),
                           "all_day": True, "title": e.get("title"), "location": e.get("location"),
                           "place": (match_place(e.get("title"), e.get("location"), places) or {}).get("name"),
                           **extra})
        else:
            s = _utc(e["start"], tz)
            en = _utc(e["end"], tz) if e.get("end") is not None else None
            d0, d1 = _local_dt(day, time(0, 0), tz), _local_dt(day + timedelta(days=1), time(0, 0), tz)
            if not (d0 <= s < d1 or (en is not None and s < d0 < en)):
                continue
            ev_out.append({"start": _iso(s, tz), "end": _iso(en, tz) if en else None, "all_day": False,
                           "title": e.get("title"), "location": e.get("location"),
                           "place": (match_place(e.get("title"), e.get("location"), places) or {}).get("name"),
                           **extra})

    free = sum(s["minutes"] for s in slots)
    return {"date": day.isoformat(), "base_place": base["name"] if base else None, "events": ev_out,
            "slots": slots,
            "totals": {"busy_min": busy, "free_min": free,
                       "longest_slot_min": max((s["minutes"] for s in slots), default=0)}}
