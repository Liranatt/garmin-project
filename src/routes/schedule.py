"""Schedule: calendar-aware free training slots (per day / week), calendar refresh, places CRUD, and the
owner's own calendar entries.

Three sources are merged into every day: the Google Calendar cache (``source = "google"``), the study
pipeline's feed of classes, exams and deadlines (``"study"``), and entries typed into the site (``"mine"``).
"""
from __future__ import annotations

import datetime as _dt
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from psycopg2 import errors as pg_errors
from pydantic import BaseModel, Field, field_validator

from ..nutrition import db
from ..schedule import availability as av
from ..schedule import calendar_source as cs
from ..schedule import own_events as own
from ..schedule import study_feed as sf

router = APIRouter(prefix="/api/v1", tags=["schedule"])

STALE_HOURS = 36


# ---- helpers ---------------------------------------------------------------------------------

def _today() -> date:
    return datetime.now(av.schedule_tz()).date()


def _parse_date(raw: Optional[str], default: Optional[date] = None) -> date:
    if not raw:
        return default or _today()
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        raise HTTPException(400, "date must be YYYY-MM-DD")


def _place_json(r) -> Dict[str, Any]:
    return {"id": r["id"], "name": r["name"], "match_terms": list(r["match_terms"] or []),
            "locations": list(r["locations"] or []), "travel_min": r["travel_min"], "is_home": r["is_home"],
            "notes": r["notes"], "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None}


def _load_places(cur) -> List[Dict[str, Any]]:
    cur.execute("SELECT * FROM places ORDER BY id")
    return [_place_json(r) for r in cur.fetchall()]


def _calendar_block(cur) -> Dict[str, Any]:
    st = cs.get_state(cur)
    pulled = st["pulled_at"]
    stale = pulled is None or (datetime.now(timezone.utc) - pulled) > timedelta(hours=STALE_HOURS)
    return {"pulled_at": pulled.isoformat() if pulled else None,
            "refreshed_at": st["refreshed_at"].isoformat() if st["refreshed_at"] else None,
            "stale": stale, "error": st["error"], "study_feed": sf.status()}


def calendar_include() -> List[str]:
    """Google calendars that count (their names as the study pipeline records them), from ``CALENDAR_INCLUDE``
    (comma-separated). Empty = all. Keeps other people's shared calendars out of the owner's schedule."""
    import os

    return [c.strip() for c in os.getenv("CALENDAR_INCLUDE", "").split(",") if c.strip()]


def _events_between(cur, first: date, last: date) -> List[Dict[str, Any]]:
    tz = av.schedule_tz()
    lo = datetime.combine(first, time(0, 0), tzinfo=tz)
    hi = datetime.combine(last + timedelta(days=1), time(0, 0), tzinfo=tz)
    include = calendar_include()
    cur.execute("SELECT uid, start_at, end_at, all_day, title, location FROM calendar_events "
                "WHERE start_at < %s AND COALESCE(end_at, start_at) >= %s "
                "AND (cardinality(%s::text[]) = 0 OR calendar = ANY(%s::text[])) ORDER BY start_at, uid",
                (hi, lo, include, include))
    return [{"source": "google", "uid": r["uid"], "start": r["start_at"], "end": r["end_at"],
             "all_day": r["all_day"], "title": r["title"], "location": r["location"]} for r in cur.fetchall()]


def merge_sources(google: List[Dict[str, Any]], study: List[Dict[str, Any]],
                  mine: List[Dict[str, Any]], tz) -> List[Dict[str, Any]]:
    """All three calendars; a Google event that is the same occurrence as a study-feed event (the feed
    subscribed in Google Calendar) is dropped in favour of the study one, which knows its category."""
    def k(e):
        s = e["start"]
        return (e.get("uid") or "", s.astimezone(tz).isoformat() if isinstance(s, datetime) else s.isoformat())
    study_keys = {k(e) for e in study}
    return [e for e in google if k(e) not in study_keys] + study + mine


def _workouts_by_day(cur, first: date, last: date) -> Dict[str, List[Dict[str, Any]]]:
    """Planned/done workouts per ISO day (empty when the workouts table does not exist yet)."""
    cur.execute("SELECT to_regclass(format('%I.%I', current_schema(), 'workouts')) IS NOT NULL AS ok")
    if not cur.fetchone()["ok"]:
        return {}
    from ..coach import workouts as wk

    cur.execute("SELECT * FROM workouts WHERE date BETWEEN %s AND %s ORDER BY date, id", (first, last))
    out: Dict[str, List[Dict[str, Any]]] = {}
    for w in list(cur.fetchall()):
        j = wk.workout_json(cur, w)
        out.setdefault(j["date"], []).append({k: j[k] for k in ("id", "session_key", "label", "status",
                                                                "schedule_event_id", "progress", "start_time",
                                                                "end_time", "calendar_uid")})
    return out


def _google_fits(events: List[Dict[str, Any]], tz) -> Dict[date, set]:
    """Per local day, the sessions a Google/study event already commits to (by its title)."""
    from ..coach.workouts import sessions_for_title

    out: Dict[date, set] = {}
    for e in events:
        if e.get("source") in ("mine", "workout") or e.get("all_day"):
            continue
        fits = sessions_for_title(e.get("title"))
        if fits:
            s = e["start"]
            out.setdefault(s.astimezone(tz).date() if isinstance(s, datetime) else s, set()).update(fits)
    return out


def workout_events(wmap: Dict[str, List[Dict[str, Any]]], events: List[Dict[str, Any]], tz) -> List[Dict[str, Any]]:
    """Planned/done workouts that no calendar entry shows yet, as calendar events of their own (source "workout"):
    timed when the workout has a start time (it then blocks free time), else an all-day chip. A workout linked to a
    training entry here, planned from a Google event, or on a day whose Google calendar already has an event naming
    that session is shown by that event instead."""
    fits = _google_fits(events, tz)
    out = []
    for day, ws in wmap.items():
        d = date.fromisoformat(day)
        for w in ws:
            if w["schedule_event_id"] or w.get("calendar_uid") or w["session_key"] in fits.get(d, ()):
                continue
            ev = {"source": "workout", "id": f"w{w['id']}", "uid": f"workout-{w['id']}", "kind": "training",
                  "title": w["label"], "location": None}
            if w.get("start_time"):
                s = datetime.combine(d, time.fromisoformat(w["start_time"]), tzinfo=tz)
                e_ = datetime.combine(d, time.fromisoformat(w["end_time"]), tzinfo=tz) if w.get("end_time") else None
                if e_ is None or e_ <= s:
                    e_ = s + timedelta(hours=1)
                ev.update(start=s, end=e_, all_day=False)
            else:
                ev.update(start=d, end=d + timedelta(days=1), all_day=True)
            out.append(ev)
    return out


def _calendar_events(cur, first: date, last: date, tz):
    google = _events_between(cur, first, last)
    mine = own.load(cur, first, last, tz)
    wmap = _workouts_by_day(cur, first, last)
    events = merge_sources(google, sf.events_between(first, last, tz), mine, tz)
    return events + workout_events(wmap, events, tz), wmap


def _days(first: date, n: int) -> Dict[str, Any]:
    tz = av.schedule_tz()
    last = first + timedelta(days=n - 1)
    with db.cursor() as cur:
        cs.refresh_if_stale(cur)
        events, wmap = _calendar_events(cur, first, last, tz)
        places = _load_places(cur)
        cal = _calendar_block(cur)
    days = [av.compute_day(first + timedelta(days=i), events, places) for i in range(n)]
    from ..coach.workouts import sessions_for_title

    for d in days:
        ws = wmap.get(d["date"], [])
        d["workouts"] = ws
        for e in d["events"]:  # a training entry carries the workout planned in it that day
            if e.get("source") == "mine":
                e["workout"] = next((w for w in ws if w["schedule_event_id"] == e.get("id")), None)
            elif e.get("source") == "workout":
                e["workout"] = next((w for w in ws if f"w{w['id']}" == e.get("id")), None)
            elif not e.get("all_day"):  # Google/study event named after a session ("ריצה", "אימון גב")
                fits = sessions_for_title(e.get("title"))
                if fits:
                    e["training_for"] = fits
                    e["workout"] = next((w for w in ws if w["session_key"] in fits and not w["schedule_event_id"]
                                         and (not w.get("calendar_uid") or w["calendar_uid"] == e.get("uid"))), None)
    return {"days": days, "calendar": cal}


# ---- workout feed for Google Calendar ----------------------------------------------------------

def feed_token() -> Optional[str]:
    """WORKOUT_FEED_TOKEN: the secret file name of the subscribable workout calendar (20+ URL-safe characters)."""
    import os
    import re

    t = (os.getenv("WORKOUT_FEED_TOKEN") or "").strip()
    return t if re.fullmatch(r"[A-Za-z0-9_-]{20,}", t) else None


def _ics_text(s: str) -> str:
    return s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _workout_lines(session_key: Optional[str]) -> List[str]:
    """A weekly gym session in the calendar carries its steps (supersets, weights, rest), so the phone shows the
    whole plan without the site; with no steps, its exercises."""
    from ..coach.workouts import templates

    t = templates().get(session_key or "") or {}
    if t.get("kind") != "training":
        return []
    steps = list(t.get("intro") or []) or [i["label"] + (f": {i['how']}" if i.get("how") else "")
                                         for i in t.get("items", [])]
    out = ([f"חימום: {t['warmup']}"] if t.get("warmup") else []) + [f"• {s}" for s in steps]
    return out + [""] if out else []


def workout_feed_ics(cur, today: date, site_url: Optional[str] = None) -> str:
    """The workouts no Google event already shows (see ``workout_events``), 30 days back to 90 ahead, as iCal."""
    tz = av.schedule_tz()
    first, last = today - timedelta(days=30), today + timedelta(days=90)
    events, wmap = _calendar_events(cur, first, last, tz)
    by_id = {f"w{w['id']}": w for ws in wmap.values() for w in ws}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//health//workouts//HE", "CALSCALE:GREGORIAN",
             "METHOD:PUBLISH", "X-WR-CALNAME:אימונים", "X-WR-TIMEZONE:Asia/Jerusalem"]
    for e in events:
        if e.get("source") != "workout":
            continue
        w = by_id.get(e["id"], {})
        title = ("✓ " if w.get("status") == "done" else "") + e["title"]
        lines += ["BEGIN:VEVENT", f"UID:{e['uid']}@health", f"DTSTAMP:{stamp}", f"SUMMARY:{_ics_text(title)}"]
        if e["all_day"]:
            lines += [f"DTSTART;VALUE=DATE:{e['start'].strftime('%Y%m%d')}",
                      f"DTEND;VALUE=DATE:{e['end'].strftime('%Y%m%d')}"]
        else:
            u = lambda v: v.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: E731
            lines += [f"DTSTART:{u(e['start'])}", f"DTEND:{u(e['end'])}"]
        desc = _workout_lines(w.get("session_key"))
        if site_url and w.get("session_key"):
            desc.append(site_url.rstrip('/') + '/#plan?w=' + w['session_key'])
        if desc:
            lines.append(f"DESCRIPTION:{_ics_text(chr(10).join(desc))}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(x) for x in lines) + "\r\n"


def _fold(line: str) -> str:
    """iCal content lines are at most 75 octets: continue on the next line after a space, never mid-character."""
    out, cur, limit = [], b"", 75
    for ch in line:
        b = ch.encode("utf-8")
        if len(cur) + len(b) > limit:
            out.append(cur.decode("utf-8"))
            cur, limit = b"", 74
        cur += b
    out.append(cur.decode("utf-8"))
    return "\r\n ".join(out)


feed_router = APIRouter(tags=["feed"])


@feed_router.get("/cal/{name}.ics")
def workout_feed(name: str):
    """The subscribable workout calendar, without the site password (Google Calendar cannot log in): the secret
    file name is the key. Anything else is a plain 404."""
    import hmac

    from fastapi.responses import Response

    tok = feed_token()
    if not tok or not hmac.compare_digest(name.encode(), tok.encode()):
        raise HTTPException(404, "Not Found")
    import os

    with db.cursor() as cur:
        body = workout_feed_ics(cur, _today(), os.getenv("SITE_URL") or None)
    return Response(body, media_type="text/calendar; charset=utf-8",
                    headers={"Cache-Control": "no-store", "Content-Disposition": "inline; filename=workouts.ics"})


@router.get("/schedule/feed-url")
def workout_feed_url(request: Request):
    """The address to subscribe to in Google Calendar ("From URL"); behind the site password like every /api call."""
    tok = feed_token()
    if not tok:
        return {"url": None}
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    if host and not host.startswith(("127.", "localhost")):
        proto = "https"
    return {"url": f"{proto}://{host}/cal/{tok}.ics" if host else None}


# ---- schedule --------------------------------------------------------------------------------

def mark_now(day: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """Today's slots: ``past`` once a slot has ended, ``remaining_min`` from now (or from its start)."""
    for s in day["slots"]:
        st, en = datetime.fromisoformat(s["start"]), datetime.fromisoformat(s["end"])
        s["past"] = en <= now
        s["remaining_min"] = max(0, int((en - max(st, now)).total_seconds() // 60))
    return day


@router.get("/schedule/today")
def schedule_today():
    res = _days(_today(), 1)
    return {**mark_now(res["days"][0], datetime.now(av.schedule_tz())), "calendar": res["calendar"]}


@router.get("/schedule/day")
def schedule_day(date: Optional[str] = None):
    res = _days(_parse_date(date), 1)
    return {**res["days"][0], "calendar": res["calendar"]}


@router.get("/schedule/week")
def schedule_week(start: Optional[str] = None):
    first = _parse_date(start)
    res = _days(first, 7)
    return {"start": first.isoformat(), "days": res["days"], "calendar": res["calendar"]}


@router.post("/schedule/refresh")
def schedule_refresh():
    with db.cursor() as cur:
        result = cs.refresh_calendar(cur)
        cal = _calendar_block(cur)
    return {**result, "calendar": cal}


# ---- places ----------------------------------------------------------------------------------

def _clean_locations(v: List[str]) -> List[str]:
    bad = [x for x in v if x not in av.LOCATIONS]
    if bad:
        raise ValueError(f"unknown location {bad[0]!r}; use one of {', '.join(av.LOCATIONS)}")
    return list(dict.fromkeys(v))


def _clean_terms(v: List[str]) -> List[str]:
    return list(dict.fromkeys(t.strip() for t in v if t and t.strip()))


class PlaceIn(BaseModel):
    name: str = Field(max_length=120)
    match_terms: List[str] = Field(default_factory=list, max_length=50)
    locations: List[str] = Field(default_factory=list)
    travel_min: int = Field(default=0, ge=0, le=180)
    is_home: bool = False
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name must not be empty")
        return v

    @field_validator("locations")
    @classmethod
    def _loc(cls, v):
        return _clean_locations(v)

    @field_validator("match_terms")
    @classmethod
    def _terms(cls, v):
        return _clean_terms(v)


class PlaceUpdate(BaseModel):
    name: Optional[str] = Field(default=None, max_length=120)
    match_terms: Optional[List[str]] = Field(default=None, max_length=50)
    locations: Optional[List[str]] = None
    travel_min: Optional[int] = Field(default=None, ge=0, le=180)
    is_home: Optional[bool] = None
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def _name(cls, v):
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("name must not be empty")
        return v

    @field_validator("locations")
    @classmethod
    def _loc(cls, v):
        return v if v is None else _clean_locations(v)

    @field_validator("match_terms")
    @classmethod
    def _terms(cls, v):
        return v if v is None else _clean_terms(v)


@router.get("/places")
def get_places():
    with db.cursor() as cur:
        return {"items": _load_places(cur), "locations": av.LOCATIONS}


@router.post("/places")
def create_place(body: PlaceIn):
    try:
        with db.cursor() as cur:
            if body.is_home:
                cur.execute("UPDATE places SET is_home = FALSE WHERE is_home")
            cur.execute("INSERT INTO places (name, match_terms, locations, travel_min, is_home, notes) "
                        "VALUES (%s,%s,%s,%s,%s,%s) RETURNING *",
                        (body.name, body.match_terms, body.locations, body.travel_min, body.is_home,
                         (body.notes or "").strip() or None))
            return _place_json(cur.fetchone())
    except pg_errors.UniqueViolation:
        raise HTTPException(409, f"a place named {body.name!r} already exists")


@router.put("/places/{place_id}")
def update_place(place_id: int, body: PlaceUpdate):
    """Partial update: only the fields present in the request change."""
    sent = {k: getattr(body, k) for k in body.model_fields_set}
    if sent.get("name", "x") is None or sent.get("travel_min", 0) is None:
        raise HTTPException(422, "name and travel_min cannot be null")
    for k in ("match_terms", "locations", "is_home"):
        if k in sent and sent[k] is None:
            raise HTTPException(422, f"{k} cannot be null")
    if "notes" in sent:
        sent["notes"] = (sent["notes"] or "").strip() or None
    try:
        with db.cursor() as cur:
            cur.execute("SELECT 1 FROM places WHERE id = %s FOR UPDATE", (place_id,))
            if not cur.fetchone():
                raise HTTPException(404, "place not found")
            if sent.get("is_home"):
                cur.execute("UPDATE places SET is_home = FALSE WHERE is_home AND id <> %s", (place_id,))
            cols = list(sent)
            sql = "UPDATE places SET " + "".join(f"{c} = %s, " for c in cols) + "updated_at = NOW() " \
                  "WHERE id = %s RETURNING *"
            cur.execute(sql, [sent[c] for c in cols] + [place_id])
            return _place_json(cur.fetchone())
    except pg_errors.UniqueViolation:
        raise HTTPException(409, f"a place named {sent.get('name')!r} already exists")


@router.delete("/places/{place_id}")
def delete_place(place_id: int):
    with db.cursor() as cur:
        cur.execute("DELETE FROM places WHERE id = %s", (place_id,))
        if not cur.rowcount:
            raise HTTPException(404, "place not found")
    return {"deleted": place_id}


# ---- the owner's own calendar entries ---------------------------------------------------------

def _aware(v: Optional[datetime]) -> Optional[datetime]:
    if v is None:
        return None
    return v if v.tzinfo else v.replace(tzinfo=av.schedule_tz())


class EventIn(BaseModel):
    title: str = Field(max_length=200)
    start: datetime
    end: datetime
    all_day: bool = False
    kind: str = "personal"
    place: Optional[str] = Field(default=None, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=2000)
    repeat_weekly_until: Optional[date] = None

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("title must not be empty")
        return v

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: str) -> str:
        if v not in own.KINDS:
            raise ValueError(f"kind must be one of {', '.join(own.KINDS)}")
        return v


class EventUpdate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    all_day: Optional[bool] = None
    kind: Optional[str] = None
    place: Optional[str] = Field(default=None, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=2000)
    repeat_weekly_until: Optional[date] = None

    @field_validator("title")
    @classmethod
    def _title(cls, v):
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("title must not be empty")
        return v

    @field_validator("kind")
    @classmethod
    def _kind(cls, v):
        if v is not None and v not in own.KINDS:
            raise ValueError(f"kind must be one of {', '.join(own.KINDS)}")
        return v


def _check_event(start: datetime, end: datetime, until: Optional[date]) -> None:
    if end <= start:
        raise HTTPException(422, "end must be after start")
    if end - start > timedelta(days=14):
        raise HTTPException(422, "an entry can last at most 14 days")
    if until is not None:
        d0 = start.astimezone(av.schedule_tz()).date()
        if until < d0:
            raise HTTPException(422, "repeat_weekly_until is before the first day")
        if (until - d0).days > own.MAX_REPEAT_DAYS:
            raise HTTPException(422, f"repeat at most {own.MAX_REPEAT_DAYS} days ahead")


@router.get("/schedule/events")
def list_events(start: Optional[str] = None, end: Optional[str] = None):
    """The owner's entries (one row per entry, not expanded) touching the days start..end."""
    tz = av.schedule_tz()
    first = _parse_date(start)
    last = _parse_date(end, first + timedelta(days=6))
    lo = datetime.combine(first, time(0, 0), tzinfo=tz)
    hi = datetime.combine(last + timedelta(days=1), time(0, 0), tzinfo=tz)
    with db.cursor() as cur:
        cur.execute("SELECT * FROM schedule_events WHERE start_at < %s "
                    "AND (end_at > %s OR repeat_weekly_until >= %s) ORDER BY start_at, id", (hi, lo, first))
        rows = cur.fetchall()
    return {"items": [own.row_json(r, tz) for r in rows], "kinds": own.KINDS}


@router.post("/schedule/events")
def create_event(body: EventIn):
    tz = av.schedule_tz()
    s, e = _aware(body.start), _aware(body.end)
    _check_event(s, e, body.repeat_weekly_until)
    with db.cursor() as cur:
        cur.execute("INSERT INTO schedule_events (title, start_at, end_at, all_day, kind, place, notes, "
                    "repeat_weekly_until) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *",
                    (body.title, s, e, body.all_day, body.kind, (body.place or "").strip() or None,
                     (body.notes or "").strip() or None, body.repeat_weekly_until))
        return own.row_json(cur.fetchone(), tz)


@router.put("/schedule/events/{event_id}")
def update_event(event_id: int, body: EventUpdate):
    """Partial update of an entry (a repeating entry changes as a whole)."""
    tz = av.schedule_tz()
    sent = {k: getattr(body, k) for k in body.model_fields_set}
    for k in ("title", "start", "end", "all_day", "kind"):
        if k in sent and sent[k] is None:
            raise HTTPException(422, f"{k} cannot be null")
    with db.cursor() as cur:
        cur.execute("SELECT * FROM schedule_events WHERE id = %s FOR UPDATE", (event_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(404, "entry not found")
        s = _aware(sent.get("start")) or row["start_at"]
        e = _aware(sent.get("end")) or row["end_at"]
        until = sent["repeat_weekly_until"] if "repeat_weekly_until" in sent else row["repeat_weekly_until"]
        _check_event(s, e, until)
        cols = {"title": sent.get("title", row["title"]), "start_at": s, "end_at": e,
                "all_day": sent.get("all_day", row["all_day"]), "kind": sent.get("kind", row["kind"]),
                "place": ((sent["place"] or "").strip() or None) if "place" in sent else row["place"],
                "notes": ((sent["notes"] or "").strip() or None) if "notes" in sent else row["notes"],
                "repeat_weekly_until": until}
        cur.execute("UPDATE schedule_events SET " + ", ".join(f"{c} = %s" for c in cols) +
                    ", updated_at = NOW() WHERE id = %s RETURNING *", [*cols.values(), event_id])
        return own.row_json(cur.fetchone(), tz)


@router.delete("/schedule/events/{event_id}")
def delete_event(event_id: int):
    with db.cursor() as cur:
        cur.execute("DELETE FROM schedule_events WHERE id = %s", (event_id,))
        if not cur.rowcount:
            raise HTTPException(404, "entry not found")
    return {"deleted": event_id}
