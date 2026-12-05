"""Schedule: calendar-aware free training slots (per day / week), calendar refresh, and places CRUD."""
from __future__ import annotations

import datetime as _dt
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from psycopg2 import errors as pg_errors
from pydantic import BaseModel, Field, field_validator

from ..nutrition import db
from ..schedule import availability as av
from ..schedule import calendar_source as cs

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
            "stale": stale, "error": st["error"]}


def _events_between(cur, first: date, last: date) -> List[Dict[str, Any]]:
    tz = av.schedule_tz()
    lo = datetime.combine(first, time(0, 0), tzinfo=tz)
    hi = datetime.combine(last + timedelta(days=1), time(0, 0), tzinfo=tz)
    cur.execute("SELECT uid, start_at, end_at, all_day, title, location FROM calendar_events "
                "WHERE start_at < %s AND COALESCE(end_at, start_at) >= %s ORDER BY start_at, uid", (hi, lo))
    return [{"start": r["start_at"], "end": r["end_at"], "all_day": r["all_day"], "title": r["title"],
             "location": r["location"]} for r in cur.fetchall()]


def _days(first: date, n: int) -> Dict[str, Any]:
    with db.cursor() as cur:
        cs.refresh_if_stale(cur)
        events = _events_between(cur, first, first + timedelta(days=n - 1))
        places = _load_places(cur)
        cal = _calendar_block(cur)
    days = [av.compute_day(first + timedelta(days=i), events, places) for i in range(n)]
    return {"days": days, "calendar": cal}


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
